"""Route a delegated voice turn to a direct reply, an LLM, or the harness.

The decision-model is the source of truth.  The router keeps a short spoken
conversation history so follow-up questions work across separate backend calls,
and it turns every failure into something the foreground model can say instead
of leaving the user in silence.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .direct import direct_reply
from .errors import AgentError, TaskCancelled
from .protocol import is_cancel_request, sanitize_speech
from .services import (
    CHAT_SYSTEM,
    HARNESS_SUMMARY_PROMPT,
    ChatClient,
    Decision,
    DecisionClient,
    HarnessRunner,
    LocalTools,
)

ProgressFn = Callable[[str], None]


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
        chat_client: ChatClient,
        harness: HarnessRunner,
        tools: LocalTools | None = None,
        *,
        history: History | None = None,
        speech_limit: int = 600,
        harness_timeout: float = 600.0,
        summarize_harness: bool = True,
        max_tool_steps: int = 4,
        decision_fallback: str = "execute_with_llm",
    ):
        self.decision_client = decision_client
        self.chat_client = chat_client
        self.harness = harness
        self.tools = tools
        self.history = history or History()
        self.speech_limit = speech_limit
        self.harness_timeout = harness_timeout
        self.summarize_harness = summarize_harness
        self.max_tool_steps = max_tool_steps
        self.decision_fallback = decision_fallback

    # ---------------------------------------------------------------- public

    def route(self, text: str, cancel_event: threading.Event | None = None,
              on_progress: ProgressFn | None = None, hint: str = "") -> RouteResult:
        text = (text or "").strip()
        if not text:
            raise AgentError("收到空的任务文本")
        if is_cancel_request(text):
            return RouteResult(decision="cancel", action="cancel", text="已停止当前任务。")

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
            local = direct_reply(text)
            if local is not None:
                self.history.add_assistant(local.text)
                return RouteResult(
                    decision=decision.choice,
                    action="direct",
                    text=local.text,
                    detail=f"本地规则: {local.rule}",
                    confidence=decision.confidence,
                    meta={"rule": local.rule},
                )
            # No local template: speaking "好的。" to a real question would be
            # worse than spending one LLM call.
            self._progress(on_progress, "本地直答没有匹配规则，改走大模型")
            result = self._run_llm(text, context_messages, cancel_event, on_progress, hint)
            result.decision = decision.choice
            result.meta["direct_fallback"] = True
            return result

        if decision.choice == "execute_with_llm":
            result = self._run_llm(text, context_messages, cancel_event, on_progress, hint)
            result.decision = decision.choice
            result.confidence = decision.confidence
            if decision_error:
                result.meta["decision_error"] = decision_error
            return result

        if decision.choice == "execute_with_harness":
            result = self._run_harness(text, context_text, cancel_event, on_progress, hint)
            result.decision = decision.choice
            result.confidence = decision.confidence
            if decision_error:
                result.meta["decision_error"] = decision_error
            return result

        raise AgentError(f"未知决策: {decision.choice}")

    # ---------------------------------------------------------------- llm

    def _run_llm(self, text: str, context_messages: list[dict[str, str]],
                 cancel_event: threading.Event | None,
                 on_progress: ProgressFn | None, hint: str = "") -> RouteResult:
        messages: list[dict[str, Any]] = [{"role": "system", "content": CHAT_SYSTEM}]
        messages.extend(context_messages)
        content = text
        if hint and hint.strip() and hint.strip() != text:
            content = f"{text}\n（前台理解：{hint[:300]}）"
        messages.append({"role": "user", "content": content})

        tools = self.tools.schemas() if self.tools is not None else None
        detail: list[str] = []
        last_content = ""

        for step in range(self.max_tool_steps):
            self._check_cancel(cancel_event)
            result = self.chat_client.complete(messages, tools=tools or None)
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
                break
            raise AgentError("大模型返回了空内容")

        if not last_content:
            raise AgentError(f"工具调用超过 {self.max_tool_steps} 步，未得到最终回答")

        speech = sanitize_speech(last_content, self.speech_limit)
        if not speech:
            raise AgentError("大模型回答无法转成语音文本")
        self.history.add_assistant(speech)
        return RouteResult(
            decision="execute_with_llm",
            action="llm",
            text=speech,
            detail="\n".join(detail) or last_content,
            meta={"tool_steps": len(detail)},
        )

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
                     on_progress: ProgressFn | None, hint: str = "") -> RouteResult:
        prompt = text
        if hint and hint.strip() and hint.strip() != text:
            prompt = f"{text}\n\n前台理解：{hint[:500]}"
        if context_text:
            prompt = f"对话上下文（供参考）：\n{context_text}\n\n当前任务：\n{prompt}"

        self._progress(on_progress, "交给执行代理处理")
        result = self.harness.run(prompt, cancel_event=cancel_event, on_progress=on_progress)
        if not result.text.strip():
            raise AgentError(
                f"执行代理没有返回内容（退出码 {result.returncode}）"
            )

        speech_source = result.text
        summarized = False
        if self.summarize_harness and len(speech_source) > 160:
            summary = self._summarize(result.text, cancel_event)
            if summary:
                speech_source = summary
                summarized = True

        speech = sanitize_speech(speech_source, self.speech_limit)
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
        try:
            self._check_cancel(cancel_event)
            result = self.chat_client.complete(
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

    @staticmethod
    def _check_cancel(cancel_event: threading.Event | None) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise TaskCancelled("任务已取消")

    def cancel_active(self) -> None:
        self.harness.cancel_active()
        if self.tools is not None:
            self.tools.cancel_active()
