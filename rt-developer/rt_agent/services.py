"""Backends behind the three routes: decision-model, DeepSeek execution
(conversation + code, one persistent session per voice run), and the optional
harness.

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
import uuid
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
DEFAULT_EXECUTE_MODEL = "deepseek-flash"
DEFAULT_DEEPSEEK_BASE = "https://api.deepseek.com"
DEFAULT_HARNESS = "dsh --profile headless"

MODES = ("direct_reply", "execute_with_llm", "execute_with_harness")

# Three-way router.  execute_with_llm now covers both ordinary conversation
# and focused code/local operations on DeepSeek Flash (thinking off); the
# harness is reserved for genuinely complex, multi-step coding work.
CRITERIA = {
    "direct_reply": (
        "简单问候、寒暄、感谢、自我介绍、时间日期等，不需要大模型生成内容，"
        "也不需要任何工具。例：你好、谢谢、现在几点、介绍一下你自己。"
    ),
    "execute_with_llm": (
        "所有需要大模型的普通请求：对话、解释、推理、翻译、写作、总结、分析文本，"
        "以及读写本地文件、运行命令/测试、对已有代码做局部聚焦的修改。"
        "例：解释一下幂等、翻译一段话、分析报错、写文案、给函数加参数校验、"
        "修一个明确的 bug、改配置、列出目录、运行测试。"
        "不要选此项：从零创建复杂的新模块/多模块项目、跨模块重构、需要反复规划迭代的任务，"
        "以及用户明确要求使用 harness 的任务。"
    ),
    "execute_with_harness": (
        "只有以下情况才使用：(1) 从零创建复杂的新模块、多模块项目或完整项目结构；"
        "(2) 明确复杂的编程任务，例如跨文件/跨模块重构、架构或框架迁移、"
        "实现完整新功能、端到端排查，且需要多轮规划—执行—验证—迭代"
        "（通常工具调用会超过 50 步）；(3) 用户明确要求使用 harness、dsh 或执行代理。"
        "普通的单文件修改、加一个函数、改配置、修一个明确 bug、普通问答，一律不要选此项。"
    ),
}

REWRITE_INSTRUCTIONS = (
    "判断用户语音转写文本是否需要先改写成更清晰、意图明确的 prompt，再交给下游模型。"
    "需要改写：口语化严重、语气词/重复多、指代不清、结构混乱、信息顺序跳跃，"
    "直接交给下游模型容易误解或漏掉约束。"
    "不需要改写：已经清晰、简洁、意图明确，或只是简单问答/短指令。"
    "宁可少改写，不要过度改写；只有明显需要整理时才判断为需要。"
)

INSTRUCTIONS = (
    "你是 Agent 的任务路由器。阅读用户输入，在三个选项中选择最匹配的一个。"
    "判断顺序：不需要模型也不需要工具的直接回答选 direct_reply；"
    "其余需要大模型的请求（对话、解释、翻译、写作、总结、分析、读写文件、"
    "运行命令/测试、局部修改代码）都选 execute_with_llm；"
    "只有从零创建复杂新模块/多模块项目、创建完整 CLI 和测试，或明确复杂、跨文件、"
    "需要多轮规划和反复验证、预计工具调用会超过 50 步的编程任务，才选 execute_with_harness；"
    "用户明确说“用 harness / 使用 dsh / 交给执行代理”时也必须选 execute_with_harness。"
    "优先选择更轻的路径，不要因为输入长、措辞复杂或听起来重要就升级到 harness。"
)

EXECUTE_SYSTEM = (
    "你是 RT 语音助手的后台执行模型。你可以进行对话、解释、推理、翻译、写作、总结，"
    "也可以读取、创建和修改本地文件，运行命令和测试。"
    "如果只是对话、解释、翻译或写作，直接用简洁的简体中文口语回答，通常不超过三句话"
    "（用户明确要求详细时除外），不必调用工具。"
    "如果需要修改代码：先读取相关文件；优先用 edit_file 做精确的最小修改，"
    "只有创建新文件或整体重写时才用 write_file；修改后运行相关测试或命令验证。"
    "最终用简洁的简体中文说明结论或改了什么、验证结果如何，不要粘贴大段代码，"
    "不要输出 Markdown 标题或表格。"
)

def execute_system_prompt(workspace: str | None = None) -> str:
    if not workspace:
        return EXECUTE_SYSTEM
    return (
        f"{EXECUTE_SYSTEM}\n"
        f"当前工作目录：{workspace}。文件路径和命令默认以这个目录为基准。"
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


def resolve_deepseek_key(explicit: str | None = None) -> tuple[str, str] | None:
    """Return ``(key, source)`` for DeepSeek, or ``None`` when not configured.

    The code-execution route and the harness both need this key.  ``explicit``
    is a path passed via ``--deepseek-key-file``; otherwise DEEPSEEK_API_KEY is
    read from the environment.
    """
    if explicit:
        path = Path(explicit).expanduser()
        if not path.exists():
            raise AgentError(f"找不到 DeepSeek API Key 文件: {path}")
        key = path.read_text(encoding="utf-8").strip()
        if not key:
            raise AgentError(f"DeepSeek API Key 文件为空: {path}")
        return key, str(path)
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key:
        return key, "env:DEEPSEEK_API_KEY"
    return None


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


def build_rewrite_decision_payload(model: str, text: str) -> dict:
    return {
        "model": model,
        "state": text,
        "questions": {
            "rewrite": {
                "type": "noul",
                "instructions": REWRITE_INSTRUCTIONS,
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

    def rewrite_probability(self, text: str) -> float:
        """P(rewrite) for the pre-rewrite decision; only high values rewrite."""
        data = http_json(
            decision_endpoint(self.base_url),
            {"Authorization": f"Bearer {self.key}", "Accept": "application/json"},
            build_rewrite_decision_payload(self.model, text),
            timeout=self.timeout,
        )
        answer = (data.get("answers") or {}).get("rewrite")
        if not isinstance(answer, dict) or answer.get("type") != "noul":
            raise AgentError(f"rewrite 决策响应缺少 noul 答案: {answer!r}")
        probability = answer.get("noul")
        if not isinstance(probability, (int, float)) or not 0 <= probability <= 1:
            raise AgentError(f"rewrite 决策概率非法: {probability!r}")
        return float(probability)


# --------------------------------------------------------------------- chat


@dataclass
class ChatResult:
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    served_model: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    raw_message: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None


class ExecuteSession:
    """One DeepSeek conversation session per voice run.

    The voice process creates exactly one of these when it starts.  Every
    ``execute_with_llm`` turn appends to the same message list, so follow-up
    questions and later code edits see the earlier turns and tool results.
    A lock serializes turns because the task pool may have more than one worker.
    """

    def __init__(self, system_prompt: str | None = None):
        self.session_id = uuid.uuid4().hex[:12]
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt or EXECUTE_SYSTEM}
        ]
        self.lock = threading.RLock()
        self._seeded = False

    def seed(self, messages: list[dict[str, str]]) -> None:
        """On the first execute turn, prepend turns that happened before it."""
        if self._seeded:
            return
        self._seeded = True
        for message in messages:
            role = message.get("role")
            content = message.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                self.messages.append({"role": role, "content": content})

    def add_user(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})

    def add_assistant(self, content: str) -> None:
        self.messages.append({"role": "assistant", "content": content})

    def turn_count(self) -> int:
        return sum(1 for message in self.messages if message.get("role") == "user")


class ChatClient:
    def __init__(self, base_url: str, key: str, model: str,
                 timeout: float = 90.0, enable_thinking: bool = False,
                 provider: str = "qwen"):
        self.base_url = base_url.rstrip("/")
        self.key = key
        self.model = model
        self.timeout = timeout
        self.enable_thinking = enable_thinking
        self.provider = provider

    def complete(self, messages: list[dict], tools: list[dict] | None = None,
                 timeout: float | None = None, max_tokens: int | None = None,
                 temperature: float | None = None) -> ChatResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        # Both providers default to thinking on; the voice path wants the short
        # answer with as little latency as possible.  Qwen and DeepSeek use
        # different wire fields for the same switch.
        if self.provider == "deepseek":
            payload["thinking"] = {
                "type": "enabled" if self.enable_thinking else "disabled"
            }
        else:
            payload["enable_thinking"] = self.enable_thinking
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
            finish_reason=choice.get("finish_reason"),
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
    """File and command tools for the focused ``execute_with_llm`` route.

    DeepSeek Flash uses these to read, edit, create and verify local code.
    The harness remains the route for long multi-file work.
    """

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
                                "description": "最多返回的字符数，默认 12000",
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
                    "name": "write_file",
                    "description": "创建或整体覆盖一个文本文件。修改已有代码时优先用 edit_file。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "文件路径"},
                            "content": {"type": "string", "description": "完整文件内容"},
                        },
                        "required": ["path", "content"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": (
                        "对文本文件做精确替换：old_text 必须只出现一次，"
                        "否则会报错；适合最小化代码修改。"
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "文件路径"},
                            "old_text": {"type": "string", "description": "要替换的原文，需唯一"},
                            "new_text": {"type": "string", "description": "替换后的文本"},
                        },
                        "required": ["path", "old_text", "new_text"],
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
                    int(arguments.get("max_chars") or 12000),
                )
            if name == "write_file":
                return self._write_file(
                    str(arguments.get("path") or ""),
                    str(arguments.get("content") or ""),
                )
            if name == "edit_file":
                return self._edit_file(
                    str(arguments.get("path") or ""),
                    str(arguments.get("old_text") or ""),
                    str(arguments.get("new_text") or ""),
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

    def _write_file(self, path: str, content: str) -> str:
        if not path:
            return "ERROR: 缺少 path"
        target = self._resolve(path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        except OSError as exc:
            return f"ERROR: 写入失败: {exc}"
        return f"WROTE {target} ({len(content)} chars)"

    def _edit_file(self, path: str, old_text: str, new_text: str) -> str:
        if not path:
            return "ERROR: 缺少 path"
        if not old_text:
            return "ERROR: old_text 不能为空"
        target = self._resolve(path)
        if not target.is_file():
            return f"ERROR: 文件不存在: {target}"
        try:
            data = target.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            return f"ERROR: 读取失败: {exc}"
        count = data.count(old_text)
        if count == 0:
            return f"ERROR: 在 {target} 中找不到 old_text，请先 read_file 确认原文"
        if count > 1:
            return (
                f"ERROR: old_text 在 {target} 中出现 {count} 次，"
                "请提供更多上下文确保只匹配一处"
            )
        updated = data.replace(old_text, new_text, 1)
        try:
            target.write_text(updated, encoding="utf-8")
        except OSError as exc:
            return f"ERROR: 写入失败: {exc}"
        return f"EDITED {target} (replaced 1 occurrence)"

    def cancel_active(self) -> None:
        with self._lock:
            proc = self._active
        if proc is not None and proc.poll() is None:
            HarnessRunner._kill_group(proc)

    def _run_command(self, command: str, timeout: float,
                     cancel_event: threading.Event | None) -> str:
        if not command.strip():
            return "ERROR: 缺少 command"
        timeout = max(1.0, min(timeout, 120.0))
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
