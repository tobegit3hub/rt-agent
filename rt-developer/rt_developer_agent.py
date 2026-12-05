#!/usr/bin/env python3
"""Continuous, interruptible voice router on Qwen-Audio-Live.

    mic -> ffmpeg (16 kHz PCM16) -> Qwen-Audio-Live WebSocket
                                      │
                     input transcript │ delegation.created
                                      ▼
                        decision-model routing
                  ┌───────────────┼────────────────┐
              direct reply    DeepSeek + tools  dsh harness (optional)
                  └───────────────┼────────────────┘
                       commentary.append
                                      │
      ffplay (24 kHz PCM16) ← output_audio.delta ← foreground voice

Controls:
    R+T / Enter   pause or resume microphone streaming
    说“取消/停止”  cancel the running task
    Ctrl+C        end the session

Examples:
    python3 rt_developer_agent.py /path/to/project
    python3 rt_developer_agent.py /path/to/project --route "把这句话翻译成英文：今天天气不错"
    python3 rt_developer_agent.py /path/to/project --route "修一下这个 bug 并补测试"
    python3 rt_developer_agent.py /path/to/project --check
    python3 rt_developer_agent.py /path/to/project --replay /tmp/question.pcm --no-playback
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import shutil
import signal
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import replace
from pathlib import Path
from urllib.parse import quote

try:
    from websockets.exceptions import InvalidStatus
    from websockets.sync.client import connect
except ImportError:  # pragma: no cover - friendly setup error
    sys.exit('Missing dependency: pip install "websockets>=15"')

from rt_agent.audio import (
    FileMic,
    Mic,
    Player,
    ffmpeg_available,
    ffplay_available,
    rms_level,
)
from rt_agent.errors import AgentError
from rt_agent.hotkey import Hotkey
from rt_agent.protocol import (
    Delegation,
    extract_delegation,
    is_cancel_request,
    normalize_task,
)
from rt_agent.rewrite import (
    DEFAULT_REWRITE_MAX_TOKENS,
    DEFAULT_REWRITE_MODEL,
    DEFAULT_REWRITE_TEMPERATURE,
    TextRewriter,
)
from rt_agent.router import History, Router
from rt_agent.services import (
    DEFAULT_DECISION_MODEL,
    DEFAULT_DEEPSEEK_BASE,
    DEFAULT_EXECUTE_MODEL,
    DEFAULT_HARNESS,
    OFFICIAL_BASE,
    OFFICIAL_LIVE,
    SHARED_BASE,
    SHARED_LIVE,
    ChatClient,
    DecisionClient,
    HarnessRunner,
    LocalTools,
    resolve_api_key,
    resolve_deepseek_key,
)
from rt_agent.tasks import Outbox, TaskManager
from rt_agent.tts import (
    DEFAULT_SAY_VOICE,
    DEFAULT_TTS_MODEL,
    DEFAULT_TTS_VOICE,
    TtsPlayer,
)
from rt_agent.ui import Printer, banner

API_KEY_ENV = "ALIYUN_API_KEY"
LIVE_SERVICE_MODEL = "qwen-audio-3.1-live"
FRONT_MODEL = "qwen-audio-4.0-realtime-preview"

DEFAULT_INSTRUCTIONS = (
    "你是 RT 实时语音助手的前台。你的职责是听用户说话：简单闲聊可以直接回答，"
    "需要后端处理的请求交给应用。\n"
    "规则：\n"
    "1. 简单问候、寒暄、感谢、自我介绍等闲聊，可以直接简短回答，不要委派。\n"
    "2. 时间日期、查询、分析、翻译、写作、执行操作、读写文件、改代码等请求，"
    "必须委派给应用处理，不要自己回答。\n"
    "3. 委派前用一句话说明你在处理；委派后保持安静，等待应用结果。\n"
    "4. 收到应用结果后不用你播报，应用会自己播报；这一轮结束后不要重复委派同一任务。\n"
    "5. 用户说“取消”或“停止”时，也要委派给应用。"
)


def send_event(ws, event_type: str, **payload) -> None:
    message = {"type": event_type, "event_id": uuid.uuid4().hex, **payload}
    ws.send(json.dumps(message, ensure_ascii=False))


def _send_raw(ws, event: dict) -> None:
    ws.send(json.dumps(event, ensure_ascii=False))


def mask_key(key: str) -> str:
    return key[:6] + "..." + key[-4:] if len(key) > 12 else "***"


# ------------------------------------------------------------------- arguments


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="持续收音、可语音打断、按 decision-model 分流的实时语音 Agent",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "workspace",
        help="工作目录；所有文件读写、命令和 harness 操作都在此目录执行",
    )

    # Mode.
    parser.add_argument("--check", action="store_true", help="检查依赖、凭证和决策端点后退出")
    parser.add_argument("--route", metavar="TEXT", help="不连语音，直接跑一次决策与执行")
    parser.add_argument("--json", action="store_true", help="配合 --route 输出 JSON")
    parser.add_argument("--replay", metavar="PCM", help="用 16 kHz PCM 文件代替麦克风做联调")
    parser.add_argument("--verbose", action="store_true", help="打印所有服务端事件")

    # Session.
    parser.add_argument("--voice", default="qingyou", help="前台音色")
    parser.add_argument("--instructions", default=DEFAULT_INSTRUCTIONS, help="前台模型提示词")
    parser.add_argument("--mic", default=":default", help="ffmpeg avfoundation 音频设备")
    parser.add_argument("--workspace-id", default=os.environ.get("DASHSCOPE_WORKSPACE_ID", ""))
    parser.add_argument("--region", default=os.environ.get("DASHSCOPE_REGION", "cn-beijing"))
    parser.add_argument("--url", default=os.environ.get("QWEN_AUDIO_URL", ""),
                        help="完整 WebSocket URL（不含 model 参数）")
    parser.add_argument("--live-model", default=LIVE_SERVICE_MODEL, help="URL 里的服务入口模型")
    parser.add_argument("--front-model", default=FRONT_MODEL, help="session.model 前台模型")

    # Credentials and endpoints.
    parser.add_argument("--key-file", help="API Key 文件；默认读 ALIYUN_API_KEY 或 .apikey")
    parser.add_argument("--base-url", help="覆盖 decision 的 compatible-mode base URL")

    # Routing backends.
    parser.add_argument("--decision-model", default=DEFAULT_DECISION_MODEL)
    parser.add_argument("--deepseek-model", default=DEFAULT_EXECUTE_MODEL,
                        help="execute_with_llm 使用的 DeepSeek 模型")
    parser.add_argument("--deepseek-key-file", help="DeepSeek API Key 文件；默认读 DEEPSEEK_API_KEY")
    parser.add_argument("--deepseek-base-url",
                        default=os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE))
    parser.add_argument("--deepseek-timeout", type=float, default=120.0)
    parser.add_argument("--tool-steps", type=int, default=50,
                        help="execute_with_llm 的最大工具调用步数")
    parser.add_argument("--escalate-to-harness", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="execute_with_llm 用完工具步数后自动升级到 harness")
    parser.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=False,
                        help="启用 DeepSeek 思考模式；默认关闭以降低语音延迟")
    parser.add_argument("--decision-timeout", type=float, default=30.0)
    parser.add_argument("--rewrite", action=argparse.BooleanOptionalAction, default=True,
                        help="决策前用 Qwen 改写语音输入，并打印改写前后文本")
    parser.add_argument("--rewrite-model", default=DEFAULT_REWRITE_MODEL,
                        help=f"改写模型，默认 {DEFAULT_REWRITE_MODEL}")
    parser.add_argument("--rewrite-temperature", type=float,
                        default=DEFAULT_REWRITE_TEMPERATURE)
    parser.add_argument("--rewrite-max-tokens", type=int,
                        default=DEFAULT_REWRITE_MAX_TOKENS)
    parser.add_argument("--rewrite-timeout", type=float, default=30.0)
    parser.add_argument("--rewrite-threshold", type=float, default=0.8,
                        help="P(需要改写) 高于此阈值才调用改写模型")
    parser.add_argument("--history-turns", type=int, default=6, help="带到后端的对话轮数")
    parser.add_argument("--speech-limit", type=int, default=600, help="播报文本最大字符数")
    parser.add_argument("--input-settle", type=float, default=1.0,
                        help="收到委派后等待用户继续说话的静默秒数，再提交完整文本")
    parser.add_argument("--announce", action=argparse.BooleanOptionalAction, default=True,
                        help="执行 execute_with_llm/harness 前先播放一段语音说明")
    parser.add_argument("--tools", action=argparse.BooleanOptionalAction, default=True,
                        help="execute_with_llm 启用本地工具（读写/编辑文件、命令）")
    parser.add_argument("--command-tool", action=argparse.BooleanOptionalAction, default=True,
                        help="允许 execute_with_llm 调用 run_command")
    parser.add_argument("--command-timeout", type=float, default=20.0)

    # Harness.
    parser.add_argument("--harness-enabled", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="启用真实 dsh harness 后端；默认开启，--no-harness-enabled 可关闭")
    parser.add_argument("--harness-min-confidence", type=float, default=0.5,
                        help="decision 选 harness 的最低置信度，低于则改走 execute_with_llm")
    parser.add_argument("--harness-cmd", default=DEFAULT_HARNESS,
                        help="harness 命令；默认 dsh --profile headless")
    parser.add_argument("--harness-timeout", type=float, default=600.0)
    parser.add_argument("--harness-json", action=argparse.BooleanOptionalAction, default=True,
                        help="给 harness 命令追加 --json 以读取进度事件")
    parser.add_argument("--summarize-harness", action=argparse.BooleanOptionalAction, default=True,
                        help="用 LLM 把长 harness 结果压缩成一句播报")

    # Interaction.
    parser.add_argument("--barge-in", action=argparse.BooleanOptionalAction, default=True,
                        help="检测到用户说话时立即停止播放")
    parser.add_argument("--barge-threshold", type=float, default=0.12,
                        help="打断所需的麦克风 RMS 阈值")
    parser.add_argument("--no-hotkey", action="store_true", help="禁用全局 R+T 热键")
    parser.add_argument("--no-playback", action="store_true", help="只打印，不播放语音")
    parser.add_argument("--tts", choices=["qwen", "say", "off"], default="qwen",
                        help="路由结果的播报方式：qwen3-tts-flash / macOS say / 关闭")
    parser.add_argument("--tts-model", default=DEFAULT_TTS_MODEL)
    parser.add_argument("--tts-voice", default=DEFAULT_TTS_VOICE)
    parser.add_argument("--tts-url", help="覆盖 TTS endpoint")
    parser.add_argument("--tts-timeout", type=float, default=45.0)
    parser.add_argument("--say-voice", default=DEFAULT_SAY_VOICE, help="say 回退音色")
    parser.add_argument("--max-workers", type=int, default=2, help="并行后台任务数")
    parser.add_argument("--idempotency-window", type=float, default=6.0,
                        help="重复委派复用结果的时间窗（秒）")
    return parser.parse_args(argv)


def resolve_endpoints(args: argparse.Namespace) -> tuple[str, str]:
    if args.workspace_id:
        base = OFFICIAL_BASE.format(workspace=args.workspace_id, region=args.region)
        live = OFFICIAL_LIVE.format(workspace=args.workspace_id, region=args.region)
    else:
        base = SHARED_BASE
        live = SHARED_LIVE
    if args.base_url:
        base = args.base_url.rstrip("/")
    if args.url:
        live = args.url
    if "model=" not in live:
        sep = "&" if "?" in live else "?"
        live = f"{live}{sep}model={quote(args.live_model)}"
    return base, live


def build_router(args: argparse.Namespace, key: str, base: str,
                 workspace: Path, trace=None) -> Router:
    decision = DecisionClient(base, key, args.decision_model, timeout=args.decision_timeout)
    deepseek = resolve_deepseek_key(args.deepseek_key_file)
    execute_client = None
    if deepseek is not None:
        execute_client = ChatClient(
            args.deepseek_base_url,
            deepseek[0],
            args.deepseek_model,
            timeout=args.deepseek_timeout,
            enable_thinking=args.enable_thinking,
            provider="deepseek",
        )
    harness = None
    if args.harness_enabled:
        harness = HarnessRunner(
            args.harness_cmd,
            cwd=workspace,
            timeout=args.harness_timeout,
            json_events=args.harness_json,
        )
    tools = None
    if args.tools:
        tools = LocalTools(
            cwd=workspace,
            command_timeout=args.command_timeout,
            allow_command=args.command_tool,
        )
    rewriter = None
    if args.rewrite:
        rewrite_client = ChatClient(
            base,
            key,
            args.rewrite_model,
            timeout=args.rewrite_timeout,
            enable_thinking=False,
            provider="qwen",
        )
        rewriter = TextRewriter(
            rewrite_client,
            temperature=args.rewrite_temperature,
            max_tokens=args.rewrite_max_tokens,
        )
    return Router(
        decision,
        execute_client,
        harness,
        tools,
        history=History(args.history_turns),
        speech_limit=args.speech_limit,
        harness_timeout=args.harness_timeout,
        summarize_harness=args.summarize_harness,
        max_tool_steps=args.tool_steps,
        escalate_to_harness=args.escalate_to_harness,
        harness_enabled=args.harness_enabled,
        harness_min_confidence=args.harness_min_confidence,
        announce_enabled=args.announce,
        workspace=str(workspace),
        rewriter=rewriter,
        rewrite_threshold=args.rewrite_threshold,
        trace=trace,
    )


# ------------------------------------------------------------------- check


def run_check(args: argparse.Namespace, key: str, key_source: str, base: str,
              live: str, workspace: Path) -> int:
    ok = True
    print("RT 语音路由 Agent · 自检")
    print(f"  workspace: {workspace}")
    print(f"  API key : {mask_key(key)} ({key_source})")
    print(f"  base    : {base}")
    print(f"  live    : {live}")
    print(f"  decision: {args.decision_model}")
    print(f"  execute : {args.deepseek_model} @ {args.deepseek_base_url} "
          f"(thinking={'on' if args.enable_thinking else 'off'})")
    if args.rewrite:
        print(f"  rewrite : {args.rewrite_model} (thinking=off, "
              f"threshold={args.rewrite_threshold:.2f})")
    else:
        print("  rewrite : disabled")
    if args.harness_enabled:
        print(f"  harness : {args.harness_cmd} "
              f"(min confidence={args.harness_min_confidence:.2f})")
    else:
        print("  harness : 已禁用 → execute_with_harness 改走 execute_with_llm")
    print(f"  tts     : {args.tts} ({args.tts_voice})")

    for name, available in (("ffmpeg", ffmpeg_available()), ("ffplay", ffplay_available())):
        print(f"  {name:<8}: {'✅' if available else '❌'}")
        if name == "ffmpeg" and not available:
            ok = False
    if args.harness_enabled:
        harness_bin = args.harness_cmd.split()[0] if args.harness_cmd.split() else ""
        harness_ok = bool(harness_bin and shutil.which(harness_bin))
        print(f"  harness bin: {'✅' if harness_ok else '❌'} {harness_bin}")
        if not harness_ok:
            ok = False

    try:
        decision = DecisionClient(base, key, args.decision_model).decide("你好")
        print(f"  decision ping: ✅ {decision.choice} ({decision.confidence:.2f})")
    except AgentError as exc:
        print(f"  decision ping: ❌ {str(exc)[:300]}")
        ok = False

    deepseek_error = False
    try:
        deepseek = resolve_deepseek_key(args.deepseek_key_file)
    except AgentError as exc:
        print(f"  deepseek key: ❌ {exc}")
        ok = False
        deepseek = None
        deepseek_error = True
    if deepseek is None:
        if not deepseek_error:
            print("  deepseek key: ❌ 未配置 DEEPSEEK_API_KEY / --deepseek-key-file")
        print("  execute_with_llm 和 execute_with_harness 将不可用")
        ok = False
    else:
        print(f"  deepseek key: {mask_key(deepseek[0])} ({deepseek[1]})")
        try:
            ping = ChatClient(
                args.deepseek_base_url,
                deepseek[0],
                args.deepseek_model,
                timeout=args.deepseek_timeout,
                enable_thinking=False,
                provider="deepseek",
            ).complete([{"role": "user", "content": "只回复两个字：可用"}])
            print(f"  deepseek ping: ✅ {ping.content}")
        except AgentError as exc:
            print(f"  deepseek ping: ❌ {str(exc)[:300]}")
            ok = False

    print("✅ 自检通过" if ok else "❌ 自检发现问题")
    return 0 if ok else 1


# ------------------------------------------------------------------- one-shot route


def run_route(args: argparse.Namespace, key: str, base: str,
              workspace: Path) -> int:
    trace = (
        (lambda message: print(message, file=sys.stderr, flush=True))
        if args.json
        else (lambda message: print(message, flush=True))
    )
    try:
        router = build_router(args, key, base, workspace, trace=trace)
    except AgentError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 1

    if not args.json:
        print(f"输入: {args.route}")
        print(f"工作目录: {workspace}")
        print(f"会话: {router.execute_session_id}")

    try:
        result = router.route(args.route)
    except AgentError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(
            json.dumps(
                {
                    "input": args.route,
                    "decision": result.decision,
                    "action": result.action,
                    "text": result.text,
                    "ok": result.ok,
                    "confidence": result.confidence,
                    "error": result.error,
                    "detail": result.detail,
                    "meta": result.meta,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        if result.meta.get("explicit_harness"):
            print(f"决策: {result.decision}（用户显式要求 harness）")
        elif result.meta.get("escalated"):
            print(
                f"决策: {result.meta.get('original_decision')} → {result.decision}"
                "（工具步数用完，自动升级）"
            )
        else:
            print(f"决策: {result.decision} ({result.confidence:.2f})")
        print(f"动作: {result.action}")
        if result.meta.get("harness_disabled"):
            print("说明: harness 后端已禁用，已改用 execute_with_llm（DeepSeek + 工具）")
        if result.meta.get("direct_wait"):
            print("播报: （无本地规则，等待前台原始语音输出，不调用大模型）")
        else:
            print(f"播报: {result.text}")
        if result.detail and result.action in ("harness", "execute"):
            detail = result.detail if len(result.detail) <= 3000 else result.detail[:3000] + "\n…"
            print(f"\n详情:\n{detail}")
        if not result.ok:
            print(f"错误: {result.error}", file=sys.stderr)
    return 0 if result.ok else 1


# ------------------------------------------------------------------- live session


def build_live_instructions(args: argparse.Namespace) -> str:
    return args.instructions.strip()


def run_live(args: argparse.Namespace, key: str, base: str, live: str,
             workspace: Path) -> int:
    if not ffmpeg_available():
        print("❌ 找不到 ffmpeg，请先安装: brew install ffmpeg", file=sys.stderr)
        return 2
    if not args.no_playback and not ffplay_available():
        print("❌ 找不到 ffplay，请先安装: brew install ffmpeg", file=sys.stderr)
        return 2

    def on_signal(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    outbox = Outbox()
    printer = Printer()
    try:
        router = build_router(
            args,
            key,
            base,
            workspace,
            trace=lambda message: printer.log(message, prefix="✎"),
        )
    except AgentError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 2
    tts = TtsPlayer(
        base_url=base,
        key=key,
        engine="off" if args.no_playback else args.tts,
        model=args.tts_model,
        voice=args.tts_voice,
        url=args.tts_url,
        say_voice=args.say_voice,
        enabled=not args.no_playback and args.tts != "off",
        logger=printer.log,
        timeout=args.tts_timeout,
    )
    tasks: TaskManager | None = None

    banner(
        [
            "  RT · 实时语音路由 Agent",
            f"  工作目录: {workspace}",
            f"  前台 : {args.front_model} · voice={args.voice}",
            f"  路由 : {args.decision_model} → 直答 / {args.deepseek_model}",
            (
                f"  harness: {args.harness_cmd}"
                if args.harness_enabled
                else "  harness: 已禁用 → execute_with_llm"
            ),
            f"  输入 : 停顿 {args.input_settle:.1f}s 后提交完整语音",
            "  操作 : R+T 或回车 暂停/继续 · 说“取消”停止任务 · Ctrl+C 退出",
            "  提示 : 外放时建议戴耳机；声音会回灌麦克风，可能触发误打断",
        ]
    )

    ws = None
    mic = None
    player = None
    hotkey = None
    commands: queue.Queue[str] = queue.Queue()
    usage_seconds = 0.0
    seen_delegations: deque[str] = deque(maxlen=200)
    source_is_file = bool(args.replay)

    state = {
        "recording": True,
        "running": True,
        "muted": False,
        "mute_since": 0.0,
        "user_turn": False,
        "last_output": 0.0,
        "loud_frames": 0,
        "file_done_at": 0.0,
        "last_commentary": 0.0,
        "asr_text": "",
        "asr_at": 0.0,
        "asr_routed": True,
        "last_delegation_at": 0.0,
        "last_ai_text_at": 0.0,
        "last_fallback_text": "",
        "last_fallback_at": 0.0,
        "ai_spoke_since_user": False,
        "pending_delegation": None,
        "last_user_activity": 0.0,
    }

    def interrupt(reason: str = "检测到用户打断，停止播放") -> None:
        assert player is not None
        player.stop()
        tts.stop()
        now = time.monotonic()
        state["muted"] = True
        state["mute_since"] = now
        state["user_turn"] = False
        state["last_output"] = now
        state["loud_frames"] = 0
        printer.newline()
        printer.log(reason, prefix="⚡")

    def assistant_allowed(now: float, audible: bool = False) -> bool:
        gap = now - state["last_output"]
        if state["muted"]:
            # After a barge-in, allow the model's next turn once the user has
            # spoken, the routed result has finished speaking, and the old
            # response stream has gone quiet.  Check the gap *before* recording
            # this delta so a fresh reply after the quiet gap is not swallowed.
            pending = tasks.pending_count() if tasks is not None else 0
            if (
                pending == 0
                and not tts.speaking()
                and state["user_turn"]
                and gap >= 0.8
            ):
                state["muted"] = False
        if audible:
            state["last_output"] = now
        return not state["muted"]

    def toggle_recording() -> None:
        if source_is_file:
            return
        if state["recording"]:
            state["recording"] = False
            send_event(ws, "session.input_audio.mute")
            printer.newline()
            printer.log("已停止录音（再按 R+T 继续）", prefix="⏸")
        else:
            state["recording"] = True
            mic.drain()
            send_event(ws, "session.input_audio.unmute")
            if player is not None and (player.speaking() or tts.speaking()):
                interrupt("恢复录音，被打断的旧回复已丢弃")
            printer.newline()
            printer.log("继续录音…", prefix="▶")

    try:
        ws = connect(
            live,
            additional_headers={"Authorization": f"Bearer {key}"},
            open_timeout=10,
            close_timeout=2,
            max_size=8 * 1024 * 1024,
        )
        send_event(
            ws,
            "session.update",
            session={
                "model": args.front_model,
                "modalities": ["text", "audio"],
                "turn_detection": {"type": "duplex"},
                "delegation": {"type": "client"},
                "voice": args.voice,
                "instructions": build_live_instructions(args),
            },
        )

        deadline = time.monotonic() + 15
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("等待 session.updated 超时")
            try:
                event = json.loads(ws.recv(timeout=remaining))
            except TimeoutError:
                raise RuntimeError("等待 session.updated 超时") from None
            kind = event.get("type")
            if kind == "session.updated":
                break
            if kind == "error":
                raise RuntimeError(
                    f"服务端拒绝会话配置: {json.dumps(event.get('error'), ensure_ascii=False)}"
                )
            if kind == "session.closed":
                raise RuntimeError("会话在就绪前被关闭")

        mic = FileMic(args.replay) if source_is_file else Mic(args.mic)
        if not mic.wait_ready():
            if source_is_file:
                raise RuntimeError(f"无法读取回放音频: {args.replay}")
            detail = "\n".join(getattr(mic, "errors", []) or []) or "没有收到音频数据"
            raise RuntimeError(
                f"无法从麦克风 {args.mic} 采集音频：\n{detail}\n"
                "请检查 系统设置 → 隐私与安全性 → 麦克风，并确认终端已获授权。"
            )
        player = Player(enabled=not args.no_playback)

        def speak_result(text: str, cancel_event: threading.Event | None) -> bool:
            # Let the foreground finish its short acknowledgement before the
            # routed result starts, so two voices never overlap.
            deadline = time.monotonic() + 2.0
            while player.speaking() and time.monotonic() < deadline:
                if cancel_event is not None and cancel_event.is_set():
                    return False
                time.sleep(0.05)
            return tts.speak(text, cancel_event)

        tasks = TaskManager(
            router,
            outbox,
            printer,
            max_workers=args.max_workers,
            idempotency_window=args.idempotency_window,
            speak=speak_result,
            stop_speaking=tts.stop,
        )

        hotkey = Hotkey(lambda: commands.put("toggle"))
        if not source_is_file:
            if hotkey.start(enable=not args.no_hotkey):
                printer.log("全局热键 R+T 已启用", prefix="⌨")
            if sys.stdin.isatty() and not args.no_hotkey:
                def enter_loop() -> None:
                    while True:
                        try:
                            line = sys.stdin.readline()
                        except Exception:  # noqa: BLE001 - stdin closed
                            return
                        if not line:
                            return
                        commands.put("toggle")

                threading.Thread(target=enter_loop, daemon=True).start()
                printer.log("也可在终端按回车切换录音", prefix="⌨")

        printer.log(f"execute session: {router.execute_session_id}", prefix="🧵")
        printer.log(f"会话已就绪 · voice={args.voice}", prefix="✅")
        printer.log("录音中，直接说话", prefix="🎙")

        while state["running"]:
            # 1) Flush progress/results from worker threads before audio.
            try:
                for event in outbox.drain():
                    if event.get("type") == "internal.direct_wait":
                        # direct_reply with no local rule: re-enable the
                        # foreground audio and do not send an LLM/TTS result.
                        state["muted"] = False
                        state["user_turn"] = False
                        state["last_output"] = time.monotonic()
                        printer.log("直答：恢复前台原始语音输出", prefix="◌")
                        continue
                    _send_raw(ws, event)
                    if event.get("type") == "session.commentary.append":
                        state["last_commentary"] = time.monotonic()
                        if not tts.enabled:
                            # No dedicated voice: fall back to letting the
                            # foreground model speak the commentary.
                            state["muted"] = False
                            state["user_turn"] = False
                            state["last_output"] = state["last_commentary"]
            except Exception as exc:  # noqa: BLE001 - surfaced as RuntimeError
                raise RuntimeError(f"发送事件失败: {exc}") from None

            # 2) Hotkey / Enter commands.
            try:
                while True:
                    commands.get_nowait()
                    toggle_recording()
            except queue.Empty:
                pass

            # 3) Send microphone audio, with local barge-in detection.
            if state["recording"]:
                for _ in range(2):
                    frame = mic.get()
                    if frame is None:
                        break
                    send_event(
                        ws,
                        "session.input_audio.append",
                        audio=base64.b64encode(frame).decode("ascii"),
                    )
                    if (
                        args.barge_in
                        and (player.speaking() or tts.speaking())
                        and rms_level(frame) > args.barge_threshold
                    ):
                        state["loud_frames"] += 1
                        if state["loud_frames"] >= 4:  # ~80 ms of speech
                            interrupt()
                            break
                    else:
                        state["loud_frames"] = 0
            else:
                mic.drain()

            # 4) Receive a few server events so the loop stays responsive.
            for _ in range(8):
                try:
                    raw = ws.recv(timeout=0.001 if state["recording"] else 0.01)
                except TimeoutError:
                    break
                if isinstance(raw, bytes):
                    continue
                event = json.loads(raw)
                kind = event.get("type")
                now = time.monotonic()

                if kind == "session.output_audio.delta":
                    pcm = base64.b64decode(event.get("delta") or "")
                    audible = bool(pcm) and rms_level(pcm) > 0.01
                    if assistant_allowed(now, audible):
                        player.feed(pcm)
                elif kind == "session.output_transcript.delta":
                    state["last_ai_text_at"] = now
                    if not state["muted"]:
                        state["ai_spoke_since_user"] = True
                    if assistant_allowed(now, audible=True):
                        printer.add("assistant", event.get("delta") or "")
                elif kind == "session.input_transcript.delta":
                    delta = event.get("delta") or ""
                    if delta:
                        if state["pending_delegation"] is not None:
                            # A delegation is waiting for the utterance to
                            # finish: keep accumulating across short pauses.
                            state["asr_text"] += delta
                            state["asr_routed"] = True
                        elif now - state["asr_at"] > max(
                            2.0, args.input_settle + 0.8
                        ):
                            state["asr_text"] = delta
                            state["asr_routed"] = False
                            state["ai_spoke_since_user"] = False
                        else:
                            state["asr_text"] += delta
                        state["asr_at"] = now
                        state["last_user_activity"] = now
                    printer.add("user", delta)
                    if state["muted"] and now - state["mute_since"] > 0.2:
                        state["user_turn"] = True
                elif kind == "session.delegation.created":
                    event_id = str(event.get("event_id") or "")
                    if event_id and event_id in seen_delegations:
                        continue
                    if event_id:
                        seen_delegations.append(event_id)
                    delegation = extract_delegation(event)
                    if delegation is None:
                        if args.verbose:
                            printer.log("忽略没有任务文本的委派", prefix="⚠")
                        continue
                    state["last_delegation_at"] = now
                    state["asr_routed"] = True
                    if (
                        state["last_fallback_at"]
                        and now - state["last_fallback_at"] < 5.0
                        and delegation.key == normalize_task(state["last_fallback_text"])
                    ):
                        printer.log("该轮已由 ASR 直接路由，忽略重复委派", prefix="↺")
                        continue
                    state["muted"] = True
                    state["mute_since"] = now
                    state["user_turn"] = False
                    state["last_output"] = now
                    # Let an already-buffered acknowledgement finish, but do
                    # not accept any more live speech for this turn.
                    player.finish()
                    tts.stop()
                    printer.newline()

                    if is_cancel_request(delegation.text):
                        # Cancellation should not wait for the settle window.
                        state["pending_delegation"] = None
                        state["asr_text"] = ""
                        state["asr_at"] = 0.0
                        state["last_user_activity"] = now
                        printer.log(f"委派（立即执行）：{delegation.text}", prefix="◇")
                        tasks.submit(delegation)
                        continue

                    # Hold the task until the user has been quiet for
                    # --input-settle seconds.  Short pauses keep accumulating
                    # text, so a sentence split across pauses is submitted whole.
                    state["pending_delegation"] = delegation
                    # Only start a fresh settle window when the delegation is
                    # the first activity or arrives well after the last ASR
                    # delta.  Repeated model delegations must not keep pushing
                    # the submission back.
                    if (
                        state["last_user_activity"] == 0.0
                        or now - state["last_user_activity"] > args.input_settle
                    ):
                        state["last_user_activity"] = now
                    printer.log(
                        f"收到委派（等待完整语音 {args.input_settle:.1f}s）："
                        f"{delegation.text}",
                        prefix="◇",
                    )
                elif kind == "session.input_audio.muted":
                    if args.verbose:
                        printer.log("[mic muted]", prefix="·")
                elif kind == "session.input_audio.unmuted":
                    if args.verbose:
                        printer.log("[mic unmuted]", prefix="·")
                elif kind == "session.thinking.appended":
                    if args.verbose:
                        printer.log("[thinking appended]", prefix="·")
                elif kind == "session.commentary.appended":
                    if args.verbose:
                        printer.log("[commentary appended]", prefix="·")
                elif kind == "session.usage.updated":
                    usage_seconds = float(
                        event.get("usage", {}).get("seconds", usage_seconds)
                    )
                elif kind == "session.closed":
                    usage_seconds = float(
                        event.get("usage", {}).get("seconds", usage_seconds)
                    )
                    reason = event.get("reason", "unknown")
                    printer.log(f"会话已关闭（{reason}）", prefix="ℹ")
                    state["running"] = False
                    break
                elif kind == "error":
                    error = event.get("error", {})
                    printer.log(
                        f"服务端错误: {json.dumps(error, ensure_ascii=False)}", prefix="❌"
                    )
                    if error.get("code") in {
                        "invalid_session_configuration",
                        "invalid_event_state",
                    }:
                        state["running"] = False
                        break
                elif args.verbose and kind:
                    printer.log(f"[{kind}]", prefix="·")

            # 5) Submit a held delegation once the user has been quiet long
            # enough.  Text from short pauses has been merged into asr_text.
            now = time.monotonic()
            pending = state["pending_delegation"]
            if (
                pending is not None
                and now - state["last_user_activity"] >= args.input_settle
            ):
                full_text = state["asr_text"].strip()
                if full_text and normalize_task(full_text) != pending.key:
                    pending = replace(
                        pending,
                        text=full_text,
                        key=normalize_task(full_text),
                    )
                state["pending_delegation"] = None
                state["asr_text"] = ""
                state["asr_at"] = 0.0
                state["asr_routed"] = True
                state["last_delegation_at"] = now
                printer.log(f"提交任务：{pending.text}", prefix="◇")
                tasks.submit(pending)

            # 6) Fallback: if the foreground never delegated this utterance,
            # route the ASR transcript ourselves.  This covers short greetings
            # and any turn the front model answered silently.
            if (
                state["pending_delegation"] is None
                and not state["asr_routed"]
                and state["asr_text"].strip()
                and now - state["asr_at"] > 1.8
                and now - state["last_delegation_at"] > 1.8
                and now - state["last_ai_text_at"] > 1.8
                and not state["ai_spoke_since_user"]
            ):
                asr_text = state["asr_text"].strip()
                state["asr_routed"] = True
                state["asr_text"] = ""
                state["asr_at"] = 0.0
                state["last_fallback_text"] = asr_text
                state["last_fallback_at"] = now
                state["muted"] = True
                state["mute_since"] = now
                state["user_turn"] = False
                state["last_output"] = now
                player.finish()
                tts.stop()
                printer.newline()
                printer.log(f"未收到委派，按 ASR 直接路由：{asr_text}", prefix="◇")
                tasks.submit(
                    Delegation(
                        delegation_id=f"asr_{uuid.uuid4().hex[:10]}",
                        text=asr_text,
                        summary="",
                        key=normalize_task(asr_text),
                        event_id="",
                        synthetic=True,
                    )
                )

            # 7) Detect a dead capture process / finished replay.
            if source_is_file:
                if getattr(mic, "finished", False) and mic.frames.empty():
                    if state["file_done_at"] == 0.0:
                        state["file_done_at"] = now
                    quiet_since = max(state["file_done_at"], state["last_commentary"])
                    if tasks.pending_count() == 0 and now - quiet_since > 6.0:
                        printer.log("回放结束", prefix="ℹ")
                        break
            elif not mic.alive():
                detail = "\n".join(getattr(mic, "errors", []) or []) or "ffmpeg 已退出"
                raise RuntimeError(f"麦克风采集中断：\n{detail}")

            # 8) UI / playback housekeeping.
            now = time.monotonic()
            printer.close_if_idle()
            if player.proc is not None and player.stdin_open and now - player.last_feed > 1.2:
                player.finish()

    except KeyboardInterrupt:
        print("\n\n👋 结束会话…", flush=True)
    except InvalidStatus as exc:
        status = getattr(getattr(exc, "response", None), "status_code", "?")
        print(
            f"\n❌ 连接被拒绝（HTTP {status}），请检查 {API_KEY_ENV} 是否有效。",
            file=sys.stderr,
            flush=True,
        )
        return 1
    except (OSError, TimeoutError, RuntimeError, AgentError) as exc:
        print(f"\n❌ {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        if tasks is not None:
            tasks.shutdown()
        tts.close()
        if ws is not None:
            try:
                send_event(ws, "session.close")
                end = time.monotonic() + 1.5
                while time.monotonic() < end:
                    try:
                        event = json.loads(ws.recv(timeout=max(0.01, end - time.monotonic())))
                    except TimeoutError:
                        break
                    if event.get("type") == "session.closed":
                        usage_seconds = float(
                            event.get("usage", {}).get("seconds", usage_seconds)
                        )
                        break
            except Exception:  # noqa: BLE001, S110 - closing best effort
                pass
            try:
                ws.close()
            except Exception:  # noqa: BLE001, S110 - close is best effort
                pass
        for resource in (hotkey, player, mic):
            if resource is not None:
                try:
                    resource.stop()
                except Exception:  # noqa: BLE001, S110 - cleanup best effort
                    pass
        if usage_seconds:
            print(f"计费时长: {usage_seconds:.1f}s", flush=True)

    return 0


# ------------------------------------------------------------------- entry


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        workspace = Path(args.workspace).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        print(f"❌ 工作目录不存在或不可访问: {args.workspace} ({exc})", file=sys.stderr)
        return 2
    if not workspace.is_dir():
        print(f"❌ 工作目录不是目录: {workspace}", file=sys.stderr)
        return 2

    # Resolve user-supplied relative paths against the launch directory before
    # switching the process into the workspace.
    for attr in ("key_file", "deepseek_key_file", "replay"):
        value = getattr(args, attr, None)
        if value:
            setattr(args, attr, str(Path(value).expanduser().resolve()))

    try:
        os.chdir(workspace)
    except OSError as exc:
        print(f"❌ 无法进入工作目录 {workspace}: {exc}", file=sys.stderr)
        return 2

    try:
        key, key_source = resolve_api_key(args.key_file)
    except AgentError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 2

    base, live = resolve_endpoints(args)

    if args.check:
        return run_check(args, key, key_source, base, live, workspace)
    if args.route is not None:
        return run_route(args, key, base, workspace)
    return run_live(args, key, base, live, workspace)


if __name__ == "__main__":
    raise SystemExit(main())
