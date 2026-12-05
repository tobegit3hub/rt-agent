"""Protocol helpers for Qwen-Audio-Live and for speech-safe output.

Only the bits the router needs are modelled here: delegation extraction,
task de-duplication keys, cancel detection, harness NDJSON parsing, and
markdown/ANSI cleanup before a result is handed back to the speaking model.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`([^`\n]*)`")
MD_LINK_RE = re.compile(r"!?\[([^\]]*)\]\(([^)]*)\)")
MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s*", re.MULTILINE)
MD_QUOTE_RE = re.compile(r"^\s{0,3}>\s?", re.MULTILINE)
MD_BULLET_RE = re.compile(r"^\s*[-*+]\s+", re.MULTILINE)
MD_RULE_RE = re.compile(r"^\s*([-*_])\1{2,}\s*$", re.MULTILINE)
MD_EMPHASIS_RE = re.compile(r"(\*\*|\*|~~)")
MULTISPACE_RE = re.compile(r"[ \t]+")
MULTINEWLINE_RE = re.compile(r"\n{3,}")
PUNCT_RE = re.compile(r"[\s\u3000，。！？、；：,.!?;:\"'“”‘’（）()\[\]【】<>《》…—\-]+")

CANCEL_PHRASES = {
    "取消",
    "取消吧",
    "取消任务",
    "取消掉",
    "停止",
    "停止吧",
    "停止任务",
    "停",
    "停一下",
    "停下来",
    "别做了",
    "不用了",
    "不用做了",
    "算了",
    "别弄了",
    "cancel",
    "stop",
    "stopit",
    "nevermind",
}


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def normalize_task(text: str) -> str:
    """Whitespace/punctuation-insensitive key used to coalesce delegations."""
    return PUNCT_RE.sub("", text or "").lower()


HARNESS_RE = re.compile(
    r"(?:用|使用|走|通过|交给|调用|启用|启动|让)\s*(?:deepseek\s*)?"
    r"(?:harness|dsh|执行代理|执行引擎|执行器)"
    r"|(?:harness|dsh)\s*(?:执行|处理|来|帮我)"
    r"|\b(?:use|run|via|with|through)\b.{0,30}\b(?:harness|dsh)\b",
    re.IGNORECASE,
)
CANCEL_RE = re.compile(
    r"^(?:请|先|帮我|麻烦)?(?:取消|停止|停下来|停一下|别做了|不用做了|算了|别弄了|"
    r"cancel|stop|stopit|nevermind)"
    r"(?:掉|一下|吧|了)?(?:刚才|当前|这个|那个){0,2}的?(?:任务|请求|工作)?$"
)


def is_cancel_request(text: str) -> bool:
    """True for short, unambiguous stop commands.

    The check only fires on a whole phrase so that a normal task such as
    "停止按钮为什么没反应" is not mistaken for a cancellation.
    """
    compact = normalize_task(text)
    if not compact:
        return False
    return compact in {normalize_task(p) for p in CANCEL_PHRASES} or bool(CANCEL_RE.match(compact))


def is_harness_request(text: str) -> bool:
    """True when the user explicitly asks to use the harness backend."""
    return bool(HARNESS_RE.search(text or ""))


def _message_text(message: Any) -> str:
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            # Realtime items use {"text": ...}; tolerate {"type":"input_text"}.
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return " ".join(parts)
    return ""


def extract_delegation(event: dict[str, Any]) -> Delegation | None:
    """Turn a session.delegation.created event into a router task.

    The foreground model fills ``arguments`` with structured arguments from the
    provider; ``summary`` is the human-readable task.  ``context.messages`` is
    used as a fallback so we never submit an empty task.
    """
    if event.get("type") != "session.delegation.created":
        return None
    delegation_id = event.get("delegation_id") or event.get("task_id")
    if not isinstance(delegation_id, str) or not delegation_id:
        return None

    summary = (event.get("summary") or "").strip()
    arguments_text = ""
    raw_arguments = event.get("arguments")
    if isinstance(raw_arguments, str):
        try:
            parsed = json.loads(raw_arguments)
        except (json.JSONDecodeError, TypeError):
            parsed = None
        if isinstance(parsed, dict):
            for key in ("request", "text", "query", "task", "input"):
                value = parsed.get(key)
                if isinstance(value, str) and value.strip():
                    arguments_text = value.strip()
                    break
    elif isinstance(raw_arguments, dict):
        for key in ("request", "text", "query", "task", "input"):
            value = raw_arguments.get(key)
            if isinstance(value, str) and value.strip():
                arguments_text = value.strip()
                break

    context = event.get("context") if isinstance(event.get("context"), dict) else {}
    context_summary = (context.get("summary") or "").strip() if isinstance(context, dict) else ""
    user_messages: list[str] = []
    for message in (context.get("messages") or []) if isinstance(context, dict) else []:
        if isinstance(message, dict) and message.get("role") == "user":
            text = _message_text(message).strip()
            if text:
                user_messages.append(text)

    # Prefer the user's own ASR wording: the foreground summary is a rewrite and
    # can change the decision class (e.g. "介绍一下你自己" becomes "prepare a
    # self-introduction", which looks like an LLM generation task).
    text = user_messages[-1] if user_messages else ""
    text = text or arguments_text or summary or context_summary
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return None

    return Delegation(
        delegation_id=delegation_id,
        text=text,
        summary=summary,
        key=normalize_task(text),
        event_id=str(event.get("event_id") or ""),
        raw=event,
    )


@dataclass(frozen=True)
class Delegation:
    delegation_id: str
    text: str
    summary: str
    key: str
    event_id: str = ""
    synthetic: bool = False
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)


def sanitize_speech(text: str, limit: int = 600) -> str:
    """Make a model/harness result readable by a TTS voice.

    Code fences are dropped (a voice cannot read a diff), markdown is
    flattened, and the result is clipped at a sentence boundary.  The limit is
    conservative because commentary.append is documented as speakable context.
    """
    if not text:
        return ""
    text = strip_ansi(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = FENCE_RE.sub(" （代码内容已省略） ", text)
    text = MD_LINK_RE.sub(lambda m: m.group(1) or m.group(2), text)
    text = INLINE_CODE_RE.sub(r"\1", text)
    text = MD_HEADING_RE.sub("", text)
    text = MD_QUOTE_RE.sub("", text)
    text = MD_BULLET_RE.sub("", text)
    text = MD_RULE_RE.sub("", text)
    text = MD_EMPHASIS_RE.sub("", text)
    text = MULTISPACE_RE.sub(" ", text)
    text = MULTINEWLINE_RE.sub("\n\n", text).strip()
    if len(text) <= limit:
        return text
    clipped = text[:limit]
    # Prefer a sentence boundary in the last third of the window.
    boundary = max(clipped.rfind("。"), clipped.rfind("！"), clipped.rfind("？"),
                   clipped.rfind("."), clipped.rfind("!"), clipped.rfind("?"))
    if boundary >= limit // 3:
        clipped = clipped[: boundary + 1]
    return clipped.rstrip() + "……"


def summarize_for_speech(text: str, limit: int = 600) -> str:
    """Trim a long result but keep the beginning, which usually holds the answer."""
    return sanitize_speech(text, limit=limit)


# ------------------------------------------------------------------ harness NDJSON


def parse_harness_line(line: str) -> dict[str, Any] | None:
    line = strip_ansi(line).strip()
    if not line.startswith("{"):
        return None
    try:
        value = json.loads(line)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def harness_result(stdout: str) -> str:
    """Extract the final answer from ``dsh --profile headless --json`` output."""
    final = ""
    chunks: list[str] = []
    for raw_line in stdout.splitlines():
        event = parse_harness_line(raw_line)
        if event is None:
            continue
        kind = event.get("type")
        if kind == "final" and isinstance(event.get("text"), str):
            final = event["text"]
        elif kind == "text" and isinstance(event.get("text"), str):
            chunks.append(event["text"])
    if final.strip():
        return final.strip()
    if chunks:
        return "".join(chunks).strip()
    # Non-JSON custom harness: return stdout minus obvious log noise.
    return stdout.strip()


def first_sentence(text: str, limit: int = 80) -> str:
    """A short progress line for the terminal and thinking.append."""
    clean = re.sub(r"\s+", " ", strip_ansi(text)).strip()
    for mark in "。！？.!?\n":
        pos = clean.find(mark)
        if 0 <= pos < limit:
            return clean[: pos + 1]
    if len(clean) <= limit:
        return clean
    return clean[:limit] + "…"
