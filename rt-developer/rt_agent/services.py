"""Backends behind the three routes: decision-model, Qwen chat, and the harness.

Everything here is standard library only.  The HTTP shape follows the
``execute_tool_decision`` reference implementation (System One payload,
OpenAI-compatible chat), while the harness runner adds streaming progress and
cancellation so a voice user can stop a long task.
"""

from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import AgentError, TaskCancelled
from .protocol import first_sentence, parse_harness_line, strip_ansi

SHARED_BASE = "https://maas.qianwenaiapi.com/compatible-mode/v1"
SHARED_LIVE = "wss://maas.qianwenaiapi.com/api-ws/v1/live"
OFFICIAL_BASE = "https://{workspace}.{region}.maas.aliyuncs.com/compatible-mode/v1"
OFFICIAL_LIVE = "wss://{workspace}.{region}.maas.aliyuncs.com/api-ws/v1/live"

DEFAULT_DECISION_MODEL = "decision-model"
DEFAULT_CHAT_MODEL = "qwen3.8-flash"
DEFAULT_HARNESS = "dsh --profile headless"

MODES = ("direct_reply", "execute_with_llm", "execute_with_harness")

# Verbatim from maas-101/aliyun/execute_tool_decision/decision.py so the voice
# router classifies input exactly like the reference CLI.
CRITERIA = {
    "direct_reply": (
        "简单问候、闲聊、寒暄，或无需推理的概念解释、简单事实，"
        "既不需要调用工具，也不需要 LLM 生成回答。"
        "例：你好、在吗、谢谢、介绍一下你自己。"
    ),
    "execute_with_llm": (
        "一次 LLM 调用，或一次明确的工具调用（单步）即可完成：需要模型理解、推理、"
        "分析、写作或翻译，但不改动代码、不需要多步有依赖的执行。"
        "典型包括单步工具调用，如列出本地目录、读取指定文件、运行一条给定命令、"
        "访问给定 URL、搜索新闻或网页、查天气；也包括纯 LLM 任务，"
        "如解释代码、分析报错根因、比较两个方案、润色或翻译文字。"
    ),
    "execute_with_harness": (
        "需要修改代码、生成代码，或跨文件、多步骤、长链条地操作环境，"
        "依赖规划—执行—验证—迭代的完整 agent 循环。"
        "例：修 bug 并改代码、实现新功能、跨模块重构、框架迁移、"
        "端到端排查、实现功能并补测试、批量修改多个文件。"
    ),
}

INSTRUCTIONS = (
    "你是编码 Agent 的任务路由器。阅读用户输入，判断完成任务所需的执行方式，"
    "在三个选项中选择最匹配的一个。只依据任务本身是否需要调用工具、"
    "是否需要改代码/生成代码、以及步骤数量来判断："
    "简单问候和无需工具的直接回答选 direct_reply；"
    "一次 LLM 调用、或一次单步工具调用就能完成（哪怕需要推理），"
    "例如列目录、读文件、运行一条命令、搜索新闻、访问网页、翻译润色，选 execute_with_llm；"
    "一旦要改代码、生成代码，或需要多个有依赖的工具步骤，就选 execute_with_harness。"
    "不要因为输入很长或措辞复杂就选择更重的路径。"
)

CHAT_SYSTEM = (
    "你是实时语音助手。用简体中文口语回答，简洁自然，通常不超过三句话；"
    "不要输出 Markdown、列表、表格或代码块。需要查看本地文件或运行命令时，"
    "调用提供的工具，并把工具结果转述成一句口语结论。"
)

HARNESS_SUMMARY_PROMPT = (
    "把下面的执行结果压缩成一句适合语音播报的中文结论，最多 80 字。"
    "保留关键结论；文件名、路径、数字必须与原文完全一致，不要改写或合并。"
    "不要读代码、日志或 Markdown。"
)


# --------------------------------------------------------------------- key loading


def _candidate_key_files() -> list[Path]:
    root = Path(__file__).resolve().parent.parent
    candidates = [
        Path.cwd() / ".apikey",
        root / ".apikey",
        # Convenience for this workspace; the file is outside the repo and is
        # never copied into rt-developer.
        root.parent.parent / "maas-101" / "aliyun" / ".apikey",
    ]
    env_file = os.environ.get("RT_AGENT_KEY_FILE", "").strip()
    if env_file:
        candidates.insert(0, Path(env_file).expanduser())
    return candidates


def resolve_api_key(explicit: str | None = None) -> tuple[str, str]:
    """Return ``(key, source)`` for DashScope/Bailian and the live session."""
    if explicit:
        path = Path(explicit).expanduser()
        if not path.exists():
            raise AgentError(f"找不到 API Key 文件: {path}")
        key = path.read_text(encoding="utf-8").strip()
        if not key:
            raise AgentError(f"API Key 文件为空: {path}")
        return key, str(path)

    for env_name in ("ALIYUN_API_KEY", "DASHSCOPE_API_KEY"):
        key = os.environ.get(env_name, "").strip()
        if key:
            return key, f"env:{env_name}"

    for path in _candidate_key_files():
        if path.exists():
            key = path.read_text(encoding="utf-8").strip()
            if key:
                return key, str(path)

    raise AgentError(
        "缺少 API Key：请 export ALIYUN_API_KEY=sk-...，或用 --key-file 指向 .apikey"
    )


# --------------------------------------------------------------------- HTTP


def http_json(url: str, headers: dict[str, str], payload: dict | None = None,
              timeout: float = 60.0) -> dict:
    headers = dict(headers)
    headers.setdefault("User-Agent", "rt-agent/0.1")
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"

    last_error: Exception | None = None
    for attempt in range(2):
        request = urllib.request.Request(
            url, data=data, headers=headers, method="POST" if data is not None else "GET"
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read().decode("utf-8", "replace")
                try:
                    value = json.loads(body)
                except json.JSONDecodeError as exc:
                    raise AgentError(f"服务返回的不是 JSON: {body[:400]}") from exc
                if not isinstance(value, dict):
                    raise AgentError(f"服务返回的 JSON 不是对象: {body[:400]}")
                return value
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            raise AgentError(f"HTTP {exc.code} {exc.reason}\n{body[:1200]}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt == 0:
                time.sleep(1.0)
                continue
    raise AgentError(f"网络错误: {getattr(last_error, 'reason', last_error)}")


def decision_endpoint(base_url: str) -> str:
    return base_url.rstrip("/") + "/systemone"


def build_decision_payload(model: str, text: str) -> dict:
    return {
        "model": model,
        "state": text,
        "questions": {
            "decision": {
                "type": "choice",
                "instructions": INSTRUCTIONS,
                "criteria": CRITERIA,
            }
        },
    }


# --------------------------------------------------------------------- decision


@dataclass(frozen=True)
class Decision:
    choice: str
    confidence: float
    probabilities: dict[str, float]
    model: str = ""
    latency_ms: float | None = None
    request_id: str | None = None


def parse_decision(data: dict) -> Decision:
    answer = (data.get("answers") or {}).get("decision")
    if not isinstance(answer, dict):
        raise AgentError("decision-model 响应缺少 answers.decision")
    if answer.get("type") != "choice":
        raise AgentError(f"answers.decision.type={answer.get('type')!r}，期望 choice")
    choice = answer.get("choice")
    if choice not in MODES:
        raise AgentError(f"decision-model 返回了未知决策: {choice!r}")
    confidence = answer.get("confidence")
    if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        raise AgentError(f"decision-model confidence 非法: {confidence!r}")
    raw = answer.get("probabilities")
    if not isinstance(raw, dict) or set(raw) != set(MODES):
        raise AgentError(f"decision-model probabilities 的 key 不合法: {raw!r}")
    probabilities = {mode: float(raw[mode]) for mode in MODES}
    total = sum(probabilities.values())
    if abs(total - 1) > 1e-3:
        raise AgentError(f"decision-model probabilities 之和为 {total:.6f}，不是 1")
    return Decision(
        choice=choice,
        confidence=float(confidence),
        probabilities=probabilities,
        model=str(data.get("model", "")),
        latency_ms=data.get("latency_ms"),
        request_id=data.get("request_id"),
    )


class DecisionClient:
    def __init__(self, base_url: str, key: str, model: str = DEFAULT_DECISION_MODEL,
                 timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.key = key
        self.model = model
        self.timeout = timeout

    def decide(self, text: str) -> Decision:
        data = http_json(
            decision_endpoint(self.base_url),
            {"Authorization": f"Bearer {self.key}", "Accept": "application/json"},
            build_decision_payload(self.model, text),
            timeout=self.timeout,
        )
        return parse_decision(data)


# --------------------------------------------------------------------- chat


@dataclass
class ChatResult:
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    served_model: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    raw_message: dict[str, Any] = field(default_factory=dict)


class ChatClient:
    def __init__(self, base_url: str, key: str, model: str = DEFAULT_CHAT_MODEL,
                 timeout: float = 90.0, enable_thinking: bool = False):
        self.base_url = base_url.rstrip("/")
        self.key = key
        self.model = model
        self.timeout = timeout
        self.enable_thinking = enable_thinking

    def complete(self, messages: list[dict], tools: list[dict] | None = None,
                 timeout: float | None = None, max_tokens: int | None = None,
                 temperature: float | None = None) -> ChatResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            # Qwen3.8-flash returns reasoning_content by default; the voice
            # path wants the short spoken answer with as little latency as
            # possible, so thinking is off unless explicitly requested.
            "enable_thinking": self.enable_thinking,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if temperature is not None:
            payload["temperature"] = temperature
        data = http_json(
            self.base_url + "/chat/completions",
            {"Authorization": f"Bearer {self.key}", "Accept": "application/json"},
            payload,
            timeout=timeout or self.timeout,
        )
        choice = (data.get("choices") or [{}])[0] or {}
        message = choice.get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            content = " ".join(
                block.get("text", "") for block in content if isinstance(block, dict)
            )
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            tool_calls = []
        return ChatResult(
            content=(content or "").strip(),
            tool_calls=tool_calls,
            served_model=str(data.get("model", self.model)),
            usage=data.get("usage") or {},
            raw_message=message,
        )


# --------------------------------------------------------------------- harness


def shell_split(command: str) -> list[str]:
    import shlex

    return shlex.split(command)


@dataclass
class HarnessResult:
    text: str
    returncode: int
    stderr: str = ""
    duration: float = 0.0
    cancelled: bool = False
    timed_out: bool = False
    command: list[str] = field(default_factory=list)


class HarnessRunner:
    """Run ``dsh --profile headless`` with streaming progress and cancellation."""

    def __init__(self, command: str = DEFAULT_HARNESS, cwd: str | Path | None = None,
                 timeout: float = 600.0, json_events: bool = True,
                 env: dict[str, str] | None = None):
        self.command = shell_split(command)
        if not self.command:
            raise AgentError("harness 命令为空")
        self.cwd = str(Path(cwd).expanduser().resolve()) if cwd else str(Path.cwd())
        self.timeout = timeout
        self.json_events = json_events
        self.env = env
        self._lock = threading.Lock()
        self._active: subprocess.Popen | None = None

    def _argv(self, text: str) -> list[str]:
        argv = list(self.command)
        if self.json_events and "--json" not in argv:
            argv.append("--json")
        argv.append(text)
        return argv

    @staticmethod
    def _kill_group(proc: subprocess.Popen) -> None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.terminate()
            except OSError:
                pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.kill()
                except OSError:
                    pass

    def cancel_active(self) -> None:
        with self._lock:
            proc = self._active
        if proc is not None and proc.poll() is None:
            self._kill_group(proc)

    def run(self, text: str, cancel_event: threading.Event | None = None,
            on_progress: Callable[[str], None] | None = None) -> HarnessResult:
        argv = self._argv(text)
        env = dict(os.environ)
        if self.env:
            env.update(self.env)
        started = time.monotonic()
        try:
            proc = subprocess.Popen(
                argv,
                cwd=self.cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                start_new_session=True,
            )
        except FileNotFoundError:
            raise AgentError(
                f"找不到 harness 命令 {argv[0]!r}，请确认已安装 dsh 并在 PATH 中"
            ) from None
        except OSError as exc:
            raise AgentError(f"启动 harness 失败: {exc}") from None

        with self._lock:
            self._active = proc

        lines: queue.Queue[str | None] = queue.Queue()
        stderr_lines: list[str] = []
        reader_done = threading.Event()

        def read_stdout() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    lines.put(line)
            finally:
                reader_done.set()
                lines.put(None)

        def read_stderr() -> None:
            assert proc.stderr is not None
            for line in proc.stderr:
                stderr_lines.append(line)
                if len(stderr_lines) > 400:
                    del stderr_lines[:200]

        stdout_thread = threading.Thread(target=read_stdout, daemon=True)
        stderr_thread = threading.Thread(target=read_stderr, daemon=True)
        stdout_thread.start()
        stderr_thread.start()

        final_text = ""
        chunks: list[str] = []
        last_progress = 0.0
        timed_out = False
        cancelled = False

        def consume(line: str) -> None:
            nonlocal final_text, last_progress
            event = parse_harness_line(line)
            if event is not None:
                kind = event.get("type")
                if kind == "final" and isinstance(event.get("text"), str):
                    final_text = event["text"].strip()
                elif kind == "text" and isinstance(event.get("text"), str):
                    chunks.append(event["text"])
                elif kind == "status" and on_progress:
                    phase = event.get("phase")
                    if phase == "turn_start":
                        on_progress("开始执行任务…")
                    elif phase == "step_start":
                        step = event.get("step")
                        on_progress(f"执行第 {step} 步…")
            elif line.strip():
                # Custom harness with plain output: keep it and expose a hint.
                chunks.append(line)
                if on_progress:
                    on_progress(first_sentence(line, 60))

        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    self._kill_group(proc)
                    break
                if time.monotonic() - started > self.timeout:
                    timed_out = True
                    self._kill_group(proc)
                    break
                if proc.poll() is not None and reader_done.is_set() and lines.empty():
                    break
                try:
                    line = lines.get(timeout=0.2)
                except queue.Empty:
                    line = ""
                if line is None:
                    break
                if not line:
                    if on_progress and time.monotonic() - last_progress > 12:
                        last_progress = time.monotonic()
                        on_progress(f"仍在执行，已运行 {int(time.monotonic() - started)} 秒…")
                    continue
                consume(line)
                if on_progress and time.monotonic() - last_progress > 12:
                    last_progress = time.monotonic()
                    on_progress(f"仍在执行，已运行 {int(time.monotonic() - started)} 秒…")
        finally:
            if proc.poll() is None:
                if not cancelled and not timed_out:
                    # stdout can close just before the process exits; give it a
                    # moment so returncode is populated.
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        self._kill_group(proc)
                else:
                    self._kill_group(proc)
            stdout_thread.join(timeout=1.0)
            stderr_thread.join(timeout=1.0)
            with self._lock:
                self._active = None

        while True:
            try:
                line = lines.get_nowait()
            except queue.Empty:
                break
            if line:
                consume(line)

        duration = time.monotonic() - started
        stderr = "".join(stderr_lines).strip()

        if cancelled:
            raise TaskCancelled("任务已取消")
        if timed_out:
            raise AgentError(f"harness 执行超时（{self.timeout:.0f} 秒）")

        text_out = final_text or "".join(chunks).strip()
        if proc.returncode != 0 and not text_out:
            raise AgentError(
                f"harness 退出码 {proc.returncode}: {stderr[-1200:] or '没有输出'}"
            )
        return HarnessResult(
            text=text_out,
            returncode=proc.returncode,
            stderr=stderr[-4000:],
            duration=duration,
            command=argv,
        )


# --------------------------------------------------------------------- local tools


class LocalTools:
    """Small, auditable tool set for the single-step ``execute_with_llm`` route."""

    def __init__(self, cwd: str | Path | None = None, command_timeout: float = 20.0,
                 allow_command: bool = True):
        self.cwd = Path(cwd or Path.cwd()).expanduser().resolve()
        self.command_timeout = command_timeout
        self.allow_command = allow_command
        self._lock = threading.Lock()
        self._active: subprocess.Popen | None = None

    def schemas(self) -> list[dict[str, Any]]:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "list_directory",
                    "description": "列出目录内容。path 省略时列出当前工作目录。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "目录路径，默认 '.'"}
                        },
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "读取文本文件内容。path 相对当前工作目录。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "文件路径"},
                            "max_chars": {
                                "type": "integer",
                                "description": "最多返回的字符数，默认 4000",
                            },
                        },
                        "required": ["path"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_current_time",
                    "description": "获取本机当前日期和时间。",
                    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
                },
            },
        ]
        if self.allow_command:
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "run_command",
                        "description": "在本机运行一条 shell 命令并返回输出。仅用于单步查询。",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "command": {"type": "string", "description": "要执行的命令"},
                                "timeout_seconds": {
                                    "type": "integer",
                                    "description": f"超时秒数，默认 {int(self.command_timeout)}",
                                },
                            },
                            "required": ["command"],
                            "additionalProperties": False,
                        },
                    },
                }
            )
        return tools

    def _resolve(self, path: str) -> Path:
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = self.cwd / candidate
        return candidate.resolve()

    def execute(self, name: str, arguments: dict[str, Any],
                cancel_event: threading.Event | None = None) -> str:
        try:
            if name == "list_directory":
                return self._list_directory(str(arguments.get("path") or "."))
            if name == "read_file":
                return self._read_file(
                    str(arguments.get("path") or ""),
                    int(arguments.get("max_chars") or 4000),
                )
            if name == "get_current_time":
                from datetime import datetime

                return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %A")
            if name == "run_command":
                if not self.allow_command:
                    return "ERROR: run_command 已被 --no-command-tool 禁用"
                return self._run_command(
                    str(arguments.get("command") or ""),
                    float(arguments.get("timeout_seconds") or self.command_timeout),
                    cancel_event,
                )
            return f"ERROR: 未知工具 {name!r}"
        except TaskCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - tool failures go back to the model as text
            return f"ERROR: {exc}"

    def _list_directory(self, path: str) -> str:
        target = self._resolve(path)
        if not target.is_dir():
            return f"ERROR: 不是目录: {target}"
        entries: list[str] = []
        for child in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if child.name.startswith(".") and child.name not in (".env.example",):
                continue
            suffix = "/" if child.is_dir() else ""
            try:
                size = "" if child.is_dir() else f" ({child.stat().st_size} bytes)"
            except OSError:
                size = ""
            entries.append(f"{child.name}{suffix}{size}")
            if len(entries) >= 120:
                entries.append("…（省略更多）")
                break
        return f"{target}\n" + ("\n".join(entries) if entries else "（空目录）")

    def _read_file(self, path: str, max_chars: int) -> str:
        if not path:
            return "ERROR: 缺少 path"
        target = self._resolve(path)
        if not target.is_file():
            return f"ERROR: 文件不存在: {target}"
        max_chars = max(200, min(max_chars, 20000))
        data = target.read_text(encoding="utf-8", errors="replace")
        if len(data) > max_chars:
            data = data[:max_chars] + f"\n…（已截断，共 {len(data)} 字符）"
        return data

    def cancel_active(self) -> None:
        with self._lock:
            proc = self._active
        if proc is not None and proc.poll() is None:
            HarnessRunner._kill_group(proc)

    def _run_command(self, command: str, timeout: float,
                     cancel_event: threading.Event | None) -> str:
        if not command.strip():
            return "ERROR: 缺少 command"
        timeout = max(1.0, min(timeout, 60.0))
        proc = subprocess.Popen(
            command,
            shell=True,
            cwd=str(self.cwd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )
        assert proc.stdout is not None
        chunks: list[str] = []
        total = 0
        lock = threading.Lock()

        def read_output() -> None:
            nonlocal total
            for line in proc.stdout:
                with lock:
                    if total < 20000:
                        chunks.append(line)
                        total += len(line)

        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
        with self._lock:
            self._active = proc
        deadline = time.monotonic() + timeout
        timed_out = False
        cancelled = False
        try:
            while proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    HarnessRunner._kill_group(proc)
                    break
                if time.monotonic() > deadline:
                    timed_out = True
                    HarnessRunner._kill_group(proc)
                    break
                time.sleep(0.05)
            reader.join(timeout=1.0)
        finally:
            if proc.poll() is None:
                HarnessRunner._kill_group(proc)
            reader.join(timeout=0.5)
            try:
                proc.stdout.close()
            except OSError:
                pass
            with self._lock:
                self._active = None

        if cancelled:
            raise TaskCancelled("命令已取消")
        if timed_out:
            return f"ERROR: 命令超时（{timeout:.0f} 秒）"
        with lock:
            output = "".join(chunks)
        output = strip_ansi(output)
        if len(output) > 6000:
            output = output[:6000] + "\n…（输出已截断）"
        return f"exit={proc.returncode}\n{output}".strip()
