#!/usr/bin/env python3
"""Continuous, interruptible voice router on Qwen-Audio-Live.

    mic -> ffmpeg (16 kHz PCM16) -> Qwen-Audio-Live WebSocket
                                      │
                     input transcript │ delegation.created
                                      ▼
                        decision-model routing
                  ┌───────────────┼────────────────┐
              direct reply     Qwen chat       dsh harness
                  └───────────────┼────────────────┘
                       commentary.append
                                      │
      ffplay (24 kHz PCM16) ← output_audio.delta ← foreground voice

Controls:
    R+T / Enter   pause or resume microphone streaming
    说“取消/停止”  cancel the running task
    Ctrl+C        end the session

Examples:
    python3 voice_router.py
    python3 voice_router.py --route "把这句话翻译成英文：今天天气不错"
    python3 voice_router.py --route "修一下这个 bug 并补测试"
    python3 voice_router.py --check
    python3 voice_router.py --replay /tmp/question.pcm --no-playback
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
from rt_agent.protocol import Delegation, extract_delegation, normalize_task
from rt_agent.router import History, Router
from rt_agent.services import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_DECISION_MODEL,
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
    "你是 RT 实时语音助手的前台路由器。你的职责是听用户说话，并把每个用户请求交给应用处理。\n"
    "规则：\n"
    "1. 所有用户输入都必须委派给应用，包括问候、感谢、自我介绍、闲聊、时间日期、"
    "问答、查询、翻译、写作和操作任务。\n"
    "2. 不要自己回答任何问题；委派前最多说一句“好的”或“收到”。\n"
    "3. 收到应用结果后不用你播报，应用会自己播报。\n"
    "4. 收到应用结果后，这一轮就结束了；不要再次委派同一个任务。\n"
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
    parser.add_argument("--base-url", help="覆盖 decision/chat 的 compatible-mode base URL")

    # Routing backends.
    parser.add_argument("--decision-model", default=DEFAULT_DECISION_MODEL)
    parser.add_argument("--chat-model", default=DEFAULT_CHAT_MODEL)
    parser.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=False,
                        help="启用 Qwen 思考模式；默认关闭以降低语音延迟")
    parser.add_argument("--decision-timeout", type=float, default=30.0)
    parser.add_argument("--chat-timeout", type=float, default=90.0)
    parser.add_argument("--history-turns", type=int, default=6, help="带到后端的对话轮数")
    parser.add_argument("--speech-limit", type=int, default=600, help="播报文本最大字符数")
    parser.add_argument("--tools", action=argparse.BooleanOptionalAction, default=True,
                        help="execute_with_llm 启用本地工具（列目录/读文件/命令）")
    parser.add_argument("--command-tool", action=argparse.BooleanOptionalAction, default=True,
                        help="允许大模型调用 run_command")
    parser.add_argument("--command-timeout", type=float, default=20.0)

    # Harness.
    parser.add_argument("--harness-cmd", default=DEFAULT_HARNESS,
                        help="harness 命令；默认 dsh --profile headless")
    parser.add_argument("--harness-cwd", default="", help="harness 工作目录；默认当前目录")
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


def build_router(args: argparse.Namespace, key: str, base: str) -> Router:
    decision = DecisionClient(base, key, args.decision_model, timeout=args.decision_timeout)
    chat = ChatClient(
        base,
        key,
        args.chat_model,
        timeout=args.chat_timeout,
        enable_thinking=args.enable_thinking,
    )
    harness = HarnessRunner(
        args.harness_cmd,
        cwd=args.harness_cwd or None,
        timeout=args.harness_timeout,
        json_events=args.harness_json,
    )
    tools = None
    if args.tools:
        tools = LocalTools(
            cwd=args.harness_cwd or None,
            command_timeout=args.command_timeout,
            allow_command=args.command_tool,
        )
    return Router(
        decision,
        chat,
        harness,
        tools,
        history=History(args.history_turns),
        speech_limit=args.speech_limit,
        harness_timeout=args.harness_timeout,
        summarize_harness=args.summarize_harness,
    )


# ------------------------------------------------------------------- check


def run_check(args: argparse.Namespace, key: str, key_source: str, base: str, live: str) -> int:
    ok = True
    print("RT 语音路由 Agent · 自检")
    print(f"  API key : {mask_key(key)} ({key_source})")
    print(f"  base    : {base}")
    print(f"  live    : {live}")
    print(f"  decision: {args.decision_model}")
    print(f"  chat    : {args.chat_model} (thinking={'on' if args.enable_thinking else 'off'})")
    print(f"  harness : {args.harness_cmd}")
    print(f"  tts     : {args.tts} ({args.tts_voice})")

    for name, available in (("ffmpeg", ffmpeg_available()), ("ffplay", ffplay_available())):
        print(f"  {name:<8}: {'✅' if available else '❌'}")
        if name == "ffmpeg" and not available:
            ok = False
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

    print("✅ 自检通过" if ok else "❌ 自检发现问题")
    return 0 if ok else 1


# ------------------------------------------------------------------- one-shot route


def run_route(args: argparse.Namespace, key: str, base: str) -> int:
    router = build_router(args, key, base)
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
        print(f"输入: {args.route}")
        print(f"决策: {result.decision} ({result.confidence:.2f})")
        print(f"动作: {result.action}")
        print(f"播报: {result.text}")
        if result.detail and result.action in ("harness", "llm"):
            detail = result.detail if len(result.detail) <= 3000 else result.detail[:3000] + "\n…"
            print(f"\n详情:\n{detail}")
        if not result.ok:
            print(f"错误: {result.error}", file=sys.stderr)
    return 0 if result.ok else 1


# ------------------------------------------------------------------- live session


def build_live_instructions(args: argparse.Namespace) -> str:
    return args.instructions.strip()


def run_live(args: argparse.Namespace, key: str, base: str, live: str) -> int:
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

    router = build_router(args, key, base)
    outbox = Outbox()
    printer = Printer()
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
            f"  前台 : {args.front_model} · voice={args.voice}",
            f"  路由 : {args.decision_model} → 直答 / {args.chat_model} / {args.harness_cmd}",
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

        printer.log(f"会话已就绪 · voice={args.voice}", prefix="✅")
        printer.log("录音中，直接说话", prefix="🎙")

        while state["running"]:
            # 1) Flush progress/results from worker threads before audio.
            try:
                for event in outbox.drain():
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
                        if now - state["asr_at"] > 1.0:
                            state["asr_text"] = delta
                            state["asr_routed"] = False
                            state["ai_spoke_since_user"] = False
                        else:
                            state["asr_text"] += delta
                        state["asr_at"] = now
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
                    state["asr_text"] = ""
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
                    printer.log(f"委派：{delegation.text}", prefix="◇")
                    tasks.submit(delegation)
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

            # 5) Fallback: if the foreground never delegated this utterance,
            # route the ASR transcript ourselves.  This covers short greetings
            # and any turn the front model answered silently.
            now = time.monotonic()
            if (
                not state["asr_routed"]
                and state["asr_text"].strip()
                and now - state["asr_at"] > 1.8
                and now - state["last_delegation_at"] > 1.8
                and now - state["last_ai_text_at"] > 1.8
                and not state["ai_spoke_since_user"]
            ):
                asr_text = state["asr_text"].strip()
                state["asr_routed"] = True
                state["asr_text"] = ""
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

            # 6) Detect a dead capture process / finished replay.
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

            # 7) UI / playback housekeeping.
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
        key, key_source = resolve_api_key(args.key_file)
    except AgentError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 2

    base, live = resolve_endpoints(args)

    if args.check:
        return run_check(args, key, key_source, base, live)
    if args.route is not None:
        return run_route(args, key, base)
    return run_live(args, key, base, live)


if __name__ == "__main__":
    raise SystemExit(main())
