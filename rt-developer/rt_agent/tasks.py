"""Task execution and the outbound event queue.

Delegations arrive on the realtime socket, but decisions/LLM calls/harness runs
must not block audio.  Each task runs in a worker thread and writes progress and
results into an :class:`Outbox`; the main loop drains the outbox and performs
every WebSocket send on one thread.

The manager also coalesces the duplicate delegations that the foreground model
sometimes emits for a single user turn, and supports "取消/停止" by killing the
active harness process.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from .errors import AgentError, TaskCancelled
from .protocol import Delegation, is_cancel_request, sanitize_speech
from .router import Router, RouteResult
from .ui import Printer


class Outbox:
    """Thread-safe queue of client events; only the main loop sends them."""

    def __init__(self) -> None:
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue()

    def event(self, event_type: str, **payload: Any) -> None:
        import uuid

        self._queue.put({"type": event_type, "event_id": uuid.uuid4().hex, **payload})

    def thinking(self, delegation_id: str, content: str) -> None:
        if delegation_id and content:
            self.event("session.thinking.append", delegation_id=delegation_id,
                       content=content[:500])

    def commentary(self, delegation_id: str, content: str) -> None:
        if delegation_id and content:
            self.event("session.commentary.append", delegation_id=delegation_id,
                       content=content[:1000])

    def drain(self) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        while True:
            try:
                events.append(self._queue.get_nowait())
            except queue.Empty:
                return events


@dataclass
class Task:
    key: str
    text: str
    hint: str = ""
    delegation_ids: list[str] = field(default_factory=list)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    started: float = field(default_factory=time.monotonic)
    latest_delegation_id: str = ""
    result_text: str | None = None
    synthetic: bool = False
    cancelled_by_user: bool = False
    cancel_reported: bool = False
    lock: threading.RLock = field(default_factory=threading.RLock)

    def add_delegation(self, delegation_id: str) -> None:
        with self.lock:
            self.delegation_ids.append(delegation_id)
            self.latest_delegation_id = delegation_id


class TaskManager:
    def __init__(
        self,
        router: Router,
        outbox: Outbox,
        printer: Printer | None = None,
        *,
        max_workers: int = 2,
        idempotency_window: float = 6.0,
        speak: Callable[[str, threading.Event | None], bool] | None = None,
        stop_speaking: Callable[[], None] | None = None,
    ):
        self.router = router
        self.outbox = outbox
        self.printer = printer or Printer()
        self.idempotency_window = idempotency_window
        self.speak = speak
        self.stop_speaking = stop_speaking
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, max_workers), thread_name_prefix="rt-route"
        )
        self._lock = threading.RLock()
        self._active: dict[str, Task] = {}
        self._recent: dict[str, tuple[float, str]] = {}
        self._last_cancel_at = 0.0
        self._closed = False

    # ---------------------------------------------------------------- submit

    def submit(self, delegation: Delegation) -> Task | None:
        if is_cancel_request(delegation.text):
            now = time.monotonic()
            if now - self._last_cancel_at < 3.0:
                self.printer.log("忽略重复的取消指令", prefix="↺")
                return None
            self._last_cancel_at = now
            self.cancel_all(delegation)
            return None

        with self._lock:
            active = self._active.get(delegation.key)
            if active is not None:
                active.add_delegation(delegation.delegation_id)
                if not delegation.synthetic:
                    active.synthetic = False
                self.printer.log(
                    f"合并重复委派 {delegation.delegation_id} → {active.text[:40]}",
                    prefix="↺",
                )
                if active.result_text is not None and not delegation.synthetic:
                    # The result was already spoken but the model delegated the
                    # same turn again; answer this new delegation without rerun.
                    self.outbox.commentary(delegation.delegation_id, active.result_text)
                return active

            recent = self._recent.get(delegation.key)
            if recent is not None and time.monotonic() - recent[0] < self.idempotency_window:
                if delegation.synthetic:
                    # A repeated ASR-only turn: repeat the spoken answer.
                    self.printer.log("命中幂等缓存，重放播报", prefix="↺")
                    self._speak_async(recent[1])
                else:
                    # The foreground sometimes re-delegates a task right after
                    # receiving its result.  Replying with commentary again
                    # would trigger another delegation loop, so stay silent.
                    self.printer.log("忽略重复委派（该轮结果已处理）", prefix="↺")
                return None

            task = Task(
                key=delegation.key,
                text=delegation.text,
                hint=delegation.summary,
                synthetic=delegation.synthetic,
                delegation_ids=[delegation.delegation_id],
                latest_delegation_id=delegation.delegation_id,
            )
            self._active[delegation.key] = task

        self.printer.log(f"委派：{delegation.text}", prefix="◇")
        self._executor.submit(self._run, task)
        return task

    # ---------------------------------------------------------------- worker

    def _run(self, task: Task) -> None:
        last_progress = 0.0

        def on_progress(message: str) -> None:
            nonlocal last_progress
            now = time.monotonic()
            if now - last_progress < 0.4 and "仍在执行" not in message:
                return
            last_progress = now
            with task.lock:
                delegation_id = task.latest_delegation_id
            if not task.synthetic:
                self.outbox.thinking(delegation_id, message)
            self.printer.log(f"[进度] {message}", prefix="…")

        try:
            result = self.router.route(
                task.text,
                task.cancel_event,
                on_progress,
                hint=task.hint,
                announce=self.speak,
            )
        except TaskCancelled:
            self._finish_cancelled(task)
            return
        except AgentError as exc:
            self._finish_error(task, exc)
            return
        except Exception as exc:  # noqa: BLE001 - never kill the session thread
            self._finish_error(task, AgentError(f"{type(exc).__name__}: {exc}"))
            return

        if task.cancel_event.is_set():
            self._finish_cancelled(task)
            return

        with task.lock:
            delegation_id = task.latest_delegation_id
            task.result_text = result.text
            synthetic = task.synthetic

        if result.meta.get("direct_wait"):
            # direct_reply with no local rule: do not call an LLM and do not
            # synthesize speech.  Let the foreground's original audio continue.
            self.outbox.event("internal.direct_wait")
            self._print_result(result)
            self.printer.log("等待前台原始语音输出", prefix="◌")
            self._finish(task, None)
            return

        if not synthetic:
            self.outbox.commentary(delegation_id, result.text)
        self._print_result(result)
        self._speak(result.text, task.cancel_event)
        self.printer.log(f"完成：{task.text[:40]}", prefix="✓")
        self._finish(task, result.text)

    def _finish_cancelled(self, task: Task) -> None:
        with task.lock:
            already = task.cancelled_by_user or task.cancel_reported
            task.cancel_reported = True
            delegation_id = task.latest_delegation_id
            synthetic = task.synthetic
        if not already and delegation_id:
            if not synthetic:
                self.outbox.commentary(delegation_id, "已停止当前任务。")
            self._speak("已停止当前任务。", None)
        self.printer.log(f"已取消：{task.text[:40]}", prefix="■")
        self._finish(task, None)

    def _finish_error(self, task: Task, exc: AgentError) -> None:
        message = sanitize_speech(str(exc), 240) or "处理失败"
        with task.lock:
            delegation_id = task.latest_delegation_id
            synthetic = task.synthetic
        if not synthetic:
            self.outbox.commentary(delegation_id, f"抱歉，{message}")
        self._speak(f"抱歉，{message}", None)
        self.printer.log(f"失败：{message}", prefix="✗")
        self._finish(task, None)

    def _finish(self, task: Task, result_text: str | None) -> None:
        with self._lock:
            if self._active.get(task.key) is task:
                del self._active[task.key]
            if result_text:
                self._recent[task.key] = (time.monotonic(), result_text)
                # Keep the cache bounded.
                if len(self._recent) > 50:
                    oldest = min(self._recent, key=lambda k: self._recent[k][0])
                    self._recent.pop(oldest, None)

    def _speak(self, text: str, cancel_event: threading.Event | None) -> None:
        if self.speak is None or self._closed or not text:
            return
        try:
            self.speak(text, cancel_event)
        except Exception as exc:  # noqa: BLE001 - speech is best effort
            self.printer.log(f"TTS 失败: {exc}", prefix="⚠")

    def _print_result(self, result: RouteResult) -> None:
        self.printer.log(f"路由：{result.describe()}", prefix="→")
        if result.text:
            self.printer.log(f"播报：{result.text}", prefix="🔊")
        if result.action in ("harness", "execute") or result.meta.get("tool_steps"):
            detail = (result.detail or "").strip()
            if detail and detail != result.text:
                clipped = detail if len(detail) <= 1500 else detail[:1500] + "\n…（已截断）"
                self.printer.log("详情：\n" + clipped, prefix="▤")

    # ---------------------------------------------------------------- cancel

    def cancel_all(self, trigger: Delegation | None = None) -> int:
        with self._lock:
            tasks = list(self._active.values())
        if not tasks:
            if trigger is not None:
                if not trigger.synthetic:
                    self.outbox.commentary(trigger.delegation_id, "当前没有正在执行的任务。")
                self._speak_async("当前没有正在执行的任务。")
            return 0

        if self.stop_speaking is not None:
            try:
                self.stop_speaking()
            except Exception:  # noqa: BLE001, S110 - best effort
                pass

        for task in tasks:
            with task.lock:
                task.cancelled_by_user = True
                task.cancel_event.set()
        self.router.cancel_active()
        self.printer.log(f"取消 {len(tasks)} 个任务", prefix="■")

        if trigger is not None:
            if not trigger.synthetic:
                self.outbox.commentary(trigger.delegation_id, "已停止当前任务。")
            self._speak_async("已停止当前任务。")
            for task in tasks:
                with task.lock:
                    task.cancel_reported = True
        return len(tasks)

    def _speak_async(self, text: str) -> None:
        if self.speak is None or self._closed:
            return
        threading.Thread(target=self._speak, args=(text, None), daemon=True).start()

    def pending_count(self) -> int:
        with self._lock:
            return len(self._active)

    def active_tasks(self) -> list[Task]:
        with self._lock:
            return list(self._active.values())

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.cancel_all(None)
        self._executor.shutdown(wait=False, cancel_futures=True)
