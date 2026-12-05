"""Route a delegated voice turn to one of the three decision classes.

    direct_reply         local rules
    execute_with_llm     DeepSeek Flash + tools; conversation and code edits
    execute_with_harness  only genuinely complex coding work (disabled by default)

The decision-model is the source of truth.  A single ``ExecuteSession`` is
created for each voice process and reused by every ``execute_with_llm`` turn,
so follow-up questions and later edits share the earlier conversation and tool
results.  The real harness call is behind ``harness_enabled`` and is off by
default.
"""

from __future__ import annotations

import json
import random
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .direct import direct_reply
from .errors import AgentError, TaskCancelled, ToolLoopExhausted
from .protocol import is_cancel_request, is_harness_request, sanitize_speech
from .rewrite import TextRewriter
from .services import (
    HARNESS_SUMMARY_PROMPT,
    ChatClient,
    Decision,
    DecisionClient,
    ExecuteSession,
    HarnessRunner,
    LocalTools,
    execute_system_prompt,
)

ProgressFn = Callable[[str], None]
AnnounceFn = Callable[[str, threading.Event | None], bool]

EXECUTE_ANNOUNCEMENTS = (
    "好的，我来处理。",
    "收到，我来处理一下。",
    "好的，马上处理。",
    "没问题，交给我。",
    "行，我来看看。",
    "好的，我这就处理。",
    "收到，马上开始。",
)

HARNESS_ANNOUNCEMENTS = (
    "好的，交给执行代理处理。",
    "收到，这个任务转给执行代理。",
    "好的，我让执行代理来处理。",
    "明白，马上交给执行代理。",
    "好的，这个任务比较复杂，交给执行代理。",
)

ESCALATE_ANNOUNCEMENTS = (
    "升级到执行代理继续处理。",
    "这个任务再交给执行代理继续。",
    "我切换到执行代理继续处理。",
)


@dataclass
class RouteResult:
    decision: str
    action: str
    text: str
    detail: str = ""
    ok: bool = True
    error: str = ""
    confidence: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> str:
        parts = [f"decision={self.decision}", f"action={self.action}"]
        if self.confidence:
            parts.append(f"confidence={self.confidence:.2f}")
        if not self.ok:
            parts.append("ok=False")
        if self.meta.get("escalated"):
            parts.append("escalated=harness")
        if self.meta.get("harness_disabled"):
            parts.append("harness→execute")
        if self.meta.get("explicit_harness"):
            parts.append("explicit-harness")
        if self.meta.get("execute_session"):
            parts.append(f"session={self.meta['execute_session']}")
        return " ".join(parts)


class History:
    """Short rolling transcript used as context for backend calls."""

    def __init__(self, max_turns: int = 6):
        self.max_turns = max(4, max_turns * 2)
        self._items: list[dict[str, str]] = []
        self._lock = threading.Lock()

    def add_user(self, text: str) -> None:
        self._add("user", text)

    def add_assistant(self, text: str) -> None:
        self._add("assistant", text)

    def _add(self, role: str, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        with self._lock:
            self._items.append({"role": role, "content": text})
            self._items = self._items[-self.max_turns :]

    def messages(self) -> list[dict[str, str]]:
        with self._lock:
            return [dict(item) for item in self._items]

    def context_text(self, max_chars: int = 1200) -> str:
        lines = []
        for item in self.messages():
            role = "用户" if item["role"] == "user" else "助手"
            lines.append(f"{role}: {item['content']}")
        text = "\n".join(lines)
        if len(text) > max_chars:
            text = "…" + text[-max_chars:]
        return text


class Router:
    def __init__(
        self,
        decision_client: DecisionClient,
        execute_client: ChatClient | None,
        harness: HarnessRunner | None,
        tools: LocalTools | None = None,
        *,
        history: History | None = None,
        speech_limit: int = 600,
        harness_timeout: float = 600.0,
        summarize_harness: bool = True,
        max_tool_steps: int = 50,
        decision_fallback: str = "execute_with_llm",
        escalate_to_harness: bool = True,
        harness_enabled: bool = False,
        harness_min_confidence: float = 0.5,
        announce_enabled: bool = True,
        workspace: str | None = None,
        rewriter: TextRewriter | None = None,
        rewrite_threshold: float = 0.8,
        trace: Callable[[str], None] | None = None,
    ):
        self.decision_client = decision_client
        self.execute_client = execute_client
        self.workspace = workspace
        self.execute_session = ExecuteSession(execute_system_prompt(workspace))
        self.harness = harness
        self.tools = tools
        self.history = history or History()
        self.speech_limit = speech_limit
        self.harness_timeout = harness_timeout
        self.summarize_harness = summarize_harness
        self.max_tool_steps = max_tool_steps
        self.decision_fallback = decision_fallback
        self.escalate_to_harness = escalate_to_harness
        self.harness_enabled = harness_enabled
        self.harness_min_confidence = harness_min_confidence
        self.announce_enabled = announce_enabled
        self.rewriter = rewriter
        self._announce_lock = threading.Lock()
        self._last_announcement = ""
        self.rewrite_threshold = rewrite_threshold
        self.trace = trace

    @property
    def execute_session_id(self) -> str:
        return self.execute_session.session_id

    # ---------------------------------------------------------------- public

    def route(self, text: str, cancel_event: threading.Event | None = None,
              on_progress: ProgressFn | None = None, hint: str = "",
              announce: AnnounceFn | None = None) -> RouteResult:
        original_text = (text or "").strip()
        if not original_text:
            raise AgentError("收到空的任务文本")
        if is_cancel_request(original_text):
            return RouteResult(decision="cancel", action="cancel", text="已停止当前任务。")

        # Obvious local answers (greetings, time/date, identity) skip both the
        # rewriter and the decision-model entirely: no large-model call at all.
        early = direct_reply(original_text)
        if early is not None:
            self._trace(f"[direct] 本地直答，跳过改写和决策: {original_text}")
            self.history.add_user(original_text)
            self.history.add_assistant(early.text)
            return RouteResult(
                decision="direct_reply",
                action="direct",
                text=early.text,
                detail=f"本地规则: {early.rule}",
                confidence=1.0,
                meta={
                    "rule": early.rule,
                    "local_only": True,
                    "execute_session": self.execute_session_id,
                },
            )

        text = original_text
        if self.rewriter is not None:
            try:
                probability = self.decision_client.rewrite_probability(original_text)
                self._trace(
                    f"[rewrite-decision] P(需要改写)={probability:.2f}，"
                    f"阈值={self.rewrite_threshold:.2f}"
                )
                if probability >= self.rewrite_threshold:
                    try:
                        rewritten = self.rewriter.rewrite(original_text)
                        if rewritten.strip():
                            text = rewritten.strip()
                        self._trace(f"[rewrite] 原文: {original_text}")
                        self._trace(f"[rewrite] 改写: {text}")
                    except AgentError as exc:
                        self._trace(f"[rewrite] 改写失败，使用原文: {str(exc)[:200]}")
                else:
                    self._trace("[rewrite] 低于阈值，使用原文")
            except AgentError as exc:
                self._trace(f"[rewrite-decision] 判定失败，使用原文: {str(exc)[:200]}")

        explicit_harness = is_harness_request(original_text) or is_harness_request(text)
        if explicit_harness:
            context_messages = self.history.messages()
            context_text = self.history.context_text()
            self.history.add_user(text)
            if self.harness_enabled and self.harness is not None:
                self._trace("[harness] 用户明确要求使用 harness")
                self._announce(HARNESS_ANNOUNCEMENTS, announce, cancel_event)
                result = self._run_harness(
                    text, context_text, cancel_event, on_progress, hint
                )
                result.decision = "execute_with_harness"
                result.confidence = 1.0
                result.meta["explicit_harness"] = True
                return result
            self._trace("[harness] 用户要求 harness，但后端已禁用；改走 execute_with_llm")
            self._announce(EXECUTE_ANNOUNCEMENTS, announce, cancel_event)
            result = self._run_execute(
                text, context_messages, context_text, cancel_event, on_progress, hint,
                announce=announce,
            )
            result.decision = "execute_with_harness"
            result.action = "execute"
            result.confidence = 1.0
            result.meta["harness_disabled"] = True
            result.meta["explicit_harness"] = True
            result.meta["routed_to"] = "execute_with_llm"
            return result

        decision: Decision | None = None
        decision_error = ""
        try:
            decision = self.decision_client.decide(text)
            self._progress(on_progress, f"决策：{decision.choice}（置信度 {decision.confidence:.2f}）")
        except AgentError as exc:
            decision_error = str(exc)
            decision = Decision(
                choice=self.decision_fallback,
                confidence=0.0,
                probabilities={},
            )
            self._progress(on_progress, f"决策服务不可用，回退到 {self.decision_fallback}")

        assert decision is not None
        context_messages = self.history.messages()
        context_text = self.history.context_text()
        self.history.add_user(text)

        if decision.choice == "direct_reply":
            # Prefer the user's original wording for local rules, because the
            # rewriter may turn "现在几点" into a different phrasing.
            local = direct_reply(original_text) or direct_reply(text)
            if local is not None:
                self.history.add_assistant(local.text)
                return RouteResult(
                    decision=decision.choice,
                    action="direct",
                    text=local.text,
                    detail=f"本地规则: {local.rule}",
                    confidence=decision.confidence,
                    meta={"rule": local.rule, "execute_session": self.execute_session_id},
                )
            # No local template and no LLM call: let the foreground's original
            # voice output answer the turn.  TaskManager will not send a
            # commentary or speak TTS for this result.
            return RouteResult(
                decision=decision.choice,
                action="direct",
                text="",
                detail="无本地直答规则；等待前台原始语音输出",
                confidence=decision.confidence,
                meta={
                    "direct_wait": True,
                    "execute_session": self.execute_session_id,
                },
            )

        if decision.choice == "execute_with_llm":
            self._announce(EXECUTE_ANNOUNCEMENTS, announce, cancel_event)
            result = self._run_execute(
                text, context_messages, context_text, cancel_event, on_progress, hint,
                announce=announce,
            )
            if not result.meta.get("escalated"):
                result.decision = decision.choice
            result.confidence = decision.confidence
            if decision_error:
                result.meta["decision_error"] = decision_error
            return result

        if decision.choice == "execute_with_harness":
            if not self.harness_enabled:
                # The real dsh backend is temporarily disabled.  Route the
                # decision through the focused DeepSeek executor instead.
                self._progress(
                    on_progress,
                    "harness 后端已禁用，改用 execute_with_llm（DeepSeek + 工具）",
                )
                self._announce(EXECUTE_ANNOUNCEMENTS, announce, cancel_event)
                result = self._run_execute(
                    text, context_messages, context_text, cancel_event, on_progress, hint,
                    announce=announce,
                )
                result.decision = "execute_with_harness"
                result.action = "execute"
                result.meta["harness_disabled"] = True
                result.meta["routed_to"] = "execute_with_llm"
                result.confidence = decision.confidence
                if decision_error:
                    result.meta["decision_error"] = decision_error
                return result
            if decision.confidence < self.harness_min_confidence:
                self._progress(
                    on_progress,
                    "harness 置信度不足，改走 execute_with_llm",
                )
                self._announce(EXECUTE_ANNOUNCEMENTS, announce, cancel_event)
                result = self._run_execute(
                    text, context_messages, context_text, cancel_event, on_progress, hint,
                    announce=announce,
                )
                result.decision = "execute_with_harness"
                result.action = "execute"
                result.meta["harness_fallback"] = "low_confidence"
                result.meta["harness_confidence"] = decision.confidence
                result.confidence = decision.confidence
                if decision_error:
                    result.meta["decision_error"] = decision_error
                return result
            self._announce(HARNESS_ANNOUNCEMENTS, announce, cancel_event)
            result = self._run_harness(text, context_text, cancel_event, on_progress, hint)
            result.decision = decision.choice
            result.confidence = decision.confidence
            if decision_error:
                result.meta["decision_error"] = decision_error
            return result

        raise AgentError(f"未知决策: {decision.choice}")

    # ---------------------------------------------------------------- execute

    def _run_execute(self, text: str, context_messages: list[dict[str, str]],
                     context_text: str, cancel_event: threading.Event | None,
                     on_progress: ProgressFn | None, hint: str = "",
                     announce: AnnounceFn | None = None) -> RouteResult:
        if self.execute_client is None:
            raise AgentError(
                "execute_with_llm 需要 DeepSeek Flash：请 export DEEPSEEK_API_KEY，"
                "或用 --deepseek-key-file 指定密钥文件"
            )

        session = self.execute_session
        try:
            with session.lock:
                # On the first execute turn, seed the session with the turns
                # that happened before it (direct replies, harness results).
                session.seed(context_messages)

                content = text
                if hint and hint.strip() and hint.strip() != text:
                    content = f"{text}\n（前台理解：{hint[:300]}）"
                session.add_user(content)
                messages = session.messages

                tools = self.tools.schemas() if self.tools is not None else None
                detail: list[str] = []
                last_content = ""

                for _step in range(self.max_tool_steps):
                    self._check_cancel(cancel_event)
                    result = self.execute_client.complete(messages, tools=tools or None)
                    self._check_cancel(cancel_event)
                    if result.tool_calls:
                        messages.append(
                            {
                                "role": "assistant",
                                "content": result.content or "",
                                "tool_calls": result.tool_calls,
                            }
                        )
                        for call in result.tool_calls:
                            self._check_cancel(cancel_event)
                            name, arguments, call_id = self._parse_tool_call(call)
                            self._progress(on_progress, f"调用工具：{name}")
                            output = "ERROR: 工具未启用"
                            if self.tools is not None:
                                output = self.tools.execute(name, arguments, cancel_event)
                            detail.append(f"[tool {name}] {arguments} -> {output[:500]}")
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": call_id,
                                    "content": output[:8000],
                                }
                            )
                        continue

                    last_content = result.content.strip()
                    if last_content:
                        session.add_assistant(last_content)
                        break
                    raise AgentError("大模型返回了空内容")

                if not last_content:
                    raise ToolLoopExhausted(
                        f"工具调用超过 {self.max_tool_steps} 步，未得到最终回答",
                        "\n".join(detail),
                    )

                speech = sanitize_speech(last_content, self.speech_limit)
                if not speech:
                    raise AgentError("大模型回答无法转成语音文本")
                self.history.add_assistant(speech)
                return RouteResult(
                    decision="",
                    action="execute",
                    text=speech,
                    detail="\n".join(detail) or last_content,
                    meta={
                        "tool_steps": len(detail),
                        "execute_session": session.session_id,
                    },
                )
        except ToolLoopExhausted as exc:
            with session.lock:
                session.add_assistant("（本轮工具调用步数用完，未得到最终回答。）")
            if not self.escalate_to_harness or not self.harness_enabled:
                raise
            self._progress(
                on_progress,
                "聚焦修改用完工具步数，升级到 harness 继续完成",
            )
            self._announce(ESCALATE_ANNOUNCEMENTS, announce, cancel_event)
            note = (
                "注意：应用先用聚焦修改（execute_with_llm）尝试过，但工具步数用完仍未完成。"
                "请先检查当前工作区，确认是否已有部分修改，再继续完成任务并验证。"
            )
            result = self._run_harness(
                text,
                context_text,
                cancel_event,
                on_progress,
                hint,
                escalation_note=note,
            )
            result.meta["escalated"] = True
            result.meta["original_decision"] = "execute_with_llm"
            result.meta["execute_detail"] = exc.detail
            result.meta["execute_session"] = session.session_id
            if exc.detail:
                result.detail = (
                    "--- 聚焦修改尝试（未完成） ---\n"
                    f"{exc.detail}\n\n--- harness ---\n{result.detail}"
                )
            return result

    @staticmethod
    def _parse_tool_call(call: dict[str, Any]) -> tuple[str, dict[str, Any], str]:
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict):
            return "", {}, str((call or {}).get("id") or "")
        name = str(function.get("name") or "")
        raw = function.get("arguments")
        if isinstance(raw, dict):
            arguments = raw
        else:
            try:
                arguments = json.loads(raw or "{}")
            except (json.JSONDecodeError, TypeError):
                arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}
        return name, arguments, str(call.get("id") or "")

    # ---------------------------------------------------------------- harness

    def _run_harness(self, text: str, context_text: str,
                     cancel_event: threading.Event | None,
                     on_progress: ProgressFn | None, hint: str = "",
                     escalation_note: str = "") -> RouteResult:
        if self.harness is None:
            raise AgentError(
                "harness 后端未启用；加 --harness-enabled 或改用 execute_with_llm"
            )
        prompt = text
        if hint and hint.strip() and hint.strip() != text:
            prompt = f"{text}\n\n前台理解：{hint[:500]}"
        if escalation_note:
            prompt = f"{escalation_note}\n\n当前任务：\n{prompt}"
        if context_text:
            prompt = f"对话上下文（供参考）：\n{context_text}\n\n{prompt}"

        self._progress(on_progress, "交给执行代理处理")
        result = self.harness.run(prompt, cancel_event=cancel_event, on_progress=on_progress)
        if not result.text.strip():
            raise AgentError(
                f"执行代理没有返回内容（退出码 {result.returncode}）"
            )

        # Speak short harness output directly; only long outputs need the
        # extra summarization call.  This keeps completion latency low.
        speech = sanitize_speech(result.text, self.speech_limit)
        summarized = False
        if self.summarize_harness and len(speech) > min(300, self.speech_limit):
            summary = self._summarize(result.text, cancel_event)
            if summary:
                speech = sanitize_speech(summary, self.speech_limit)
                summarized = True

        if not speech:
            speech = "任务已经执行完成，详细结果已输出到终端。"
        self.history.add_assistant(speech)
        return RouteResult(
            decision="execute_with_harness",
            action="harness",
            text=speech,
            detail=result.text,
            ok=result.returncode == 0,
            error=result.stderr if result.returncode != 0 else "",
            meta={
                "returncode": result.returncode,
                "duration": round(result.duration, 1),
                "command": result.command,
                "summarized": summarized,
            },
        )

    def _summarize(self, raw: str, cancel_event: threading.Event | None) -> str:
        if self.execute_client is None:
            return ""
        try:
            self._check_cancel(cancel_event)
            result = self.execute_client.complete(
                [
                    {"role": "system", "content": HARNESS_SUMMARY_PROMPT},
                    {"role": "user", "content": raw[:6000]},
                ],
                max_tokens=220,
                temperature=0.2,
            )
            return result.content.strip()
        except (AgentError, TaskCancelled) as exc:
            if isinstance(exc, TaskCancelled):
                raise
            return ""

    # ---------------------------------------------------------------- helpers

    @staticmethod
    def _progress(on_progress: ProgressFn | None, message: str) -> None:
        if on_progress is not None:
            on_progress(message)

    def _pick_announcement(self, options: tuple[str, ...]) -> str:
        with self._announce_lock:
            candidates = [item for item in options if item != self._last_announcement]
            if not candidates:
                candidates = list(options)
            phrase = random.choice(candidates)
            self._last_announcement = phrase
            return phrase

    def _announce(self, options: tuple[str, ...], announce: AnnounceFn | None,
                  cancel_event: threading.Event | None) -> None:
        if not self.announce_enabled or announce is None:
            return
        phrase = self._pick_announcement(options)
        self._trace(f"[announce] {phrase}")
        try:
            announce(phrase, cancel_event)
        except Exception as exc:  # noqa: BLE001 - announcement is best effort
            self._trace(f"[announce] 播放失败: {exc}")

    def _trace(self, message: str) -> None:
        if self.trace is not None:
            self.trace(message)
        else:
            print(message, flush=True)

    @staticmethod
    def _check_cancel(cancel_event: threading.Event | None) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise TaskCancelled("任务已取消")

    def cancel_active(self) -> None:
        if self.harness is not None:
            self.harness.cancel_active()
        if self.tools is not None:
            self.tools.cancel_active()
