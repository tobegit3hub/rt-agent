#!/usr/bin/env python3
"""Minimal realtime voice agent for macOS, powered by Qwen-Audio-Live.

    mic -> ffmpeg (16 kHz PCM16) -> Qwen-Audio-Live WebSocket
    reply -> ffplay (24 kHz PCM16) -> default macOS output

Controls:
    R+T      pause / resume microphone streaming
    Ctrl+C   end the session

The model is full-duplex: it keeps listening while it speaks.  Resume the mic
with R+T while it is talking to interrupt, or pass --barge-in to interrupt by
speaking over it (headphones recommended).  The service has no documented
cancel event, so the old response may keep generating in the background; its
text and audio are dropped until you speak again and the old stream goes quiet.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import deque

try:
    from websockets.exceptions import InvalidStatus
    from websockets.sync.client import connect
except ImportError:  # pragma: no cover - friendly setup error
    sys.exit('Missing dependency: pip install "websockets>=15"')

API_KEY_ENV = "ALIYUN_API_KEY"
MODEL = "qwen-audio-3.1-live"
FRONT_MODEL = "qwen-audio-4.0-realtime-preview"
SHARED_HOST = "maas.qianwenaiapi.com"

IN_RATE = 16_000
OUT_RATE = 24_000
FRAME_MS = 20
FRAME_BYTES = IN_RATE * 2 * FRAME_MS // 1000  # 640 bytes

DEFAULT_INSTRUCTIONS = (
    "你是一个实时语音助手。回答简短、口语化、自然，通常不超过三句话。"
    "用户说话时认真听，不要重复用户的话。"
)


def rms_level(pcm: bytes) -> float:
    """Normalized RMS (0..1) of little-endian PCM16 samples."""
    usable = len(pcm) - (len(pcm) % 2)
    if usable <= 0:
        return 0.0
    samples = memoryview(pcm[:usable]).cast("h")
    total = 0
    for sample in samples:
        total += sample * sample
    return (total / len(samples)) ** 0.5 / 32768.0


def send_event(ws, event_type: str, **payload) -> None:
    ws.send(json.dumps({"type": event_type, "event_id": uuid.uuid4().hex, **payload}))


class Player:
    """Stream PCM16 mono 24 kHz into ffplay, which uses the macOS output."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled and shutil.which("ffplay") is not None
        self.proc: subprocess.Popen | None = None
        self.stdin_open = False
        self.last_feed = 0.0
        self.last_loud = 0.0

    def _spawn(self) -> None:
        self.stop()
        self.proc = subprocess.Popen(
            [
                "ffplay", "-hide_banner", "-loglevel", "error", "-nodisp",
                "-autoexit", "-f", "s16le", "-ar", str(OUT_RATE),
                "-ch_layout", "mono", "-i", "-",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        self.stdin_open = True

    def feed(self, pcm: bytes) -> None:
        if not self.enabled or not pcm:
            return
        if self.proc is None or self.proc.poll() is not None or not self.stdin_open:
            self._spawn()
        try:
            self.proc.stdin.write(pcm)
            self.proc.stdin.flush()
        except (BrokenPipeError, ValueError, OSError):
            self._spawn()
            try:
                self.proc.stdin.write(pcm)
                self.proc.stdin.flush()
            except (BrokenPipeError, ValueError, OSError):
                return
        now = time.monotonic()
        self.last_feed = now
        if rms_level(pcm) > 0.01:
            self.last_loud = now

    def speaking(self) -> bool:
        """True if meaningful audio was fed very recently."""
        return self.last_loud > 0.0 and time.monotonic() - self.last_loud < 0.6

    def finish(self) -> None:
        """Let ffplay drain its buffer, then exit."""
        if self.proc is not None and self.stdin_open:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
            self.stdin_open = False

    def stop(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.stdin and not self.proc.stdin.closed:
                    self.proc.stdin.close()
            except OSError:
                pass
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=0.3)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            self.proc = None
        self.stdin_open = False
        self.last_feed = 0.0
        self.last_loud = 0.0


class Mic:
    """Capture 16 kHz mono PCM16 from a macOS input device with ffmpeg."""

    def __init__(self, device: str):
        self.frames: queue.Queue[bytes] = queue.Queue(maxsize=100)  # ~2 s
        self.errors: deque[str] = deque(maxlen=8)
        self.proc = subprocess.Popen(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
                "-f", "avfoundation", "-i", device,
                "-ar", str(IN_RATE), "-ac", "1", "-f", "s16le", "-",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        threading.Thread(target=self._read_audio, daemon=True).start()
        threading.Thread(target=self._read_errors, daemon=True).start()

    def _read_audio(self) -> None:
        # A raw pipe can return short reads, so buffer until a full frame exists.
        pending = bytearray()
        while True:
            chunk = self.proc.stdout.read(4096)
            if not chunk:
                return
            pending.extend(chunk)
            while len(pending) >= FRAME_BYTES:
                frame = bytes(pending[:FRAME_BYTES])
                del pending[:FRAME_BYTES]
                try:
                    self.frames.put_nowait(frame)
                except queue.Full:
                    try:
                        self.frames.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        self.frames.put_nowait(frame)
                    except queue.Full:
                        pass

    def _read_errors(self) -> None:
        for raw in self.proc.stderr:
            text = raw.decode("utf-8", "replace").strip()
            if text:
                self.errors.append(text)

    def get(self) -> bytes | None:
        try:
            return self.frames.get_nowait()
        except queue.Empty:
            return None

    def drain(self) -> None:
        while True:
            try:
                self.frames.get_nowait()
            except queue.Empty:
                return

    def alive(self) -> bool:
        return self.proc.poll() is None

    def wait_ready(self, timeout: float = 4.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.alive():
                return False
            if not self.frames.empty():
                return True
            time.sleep(0.05)
        return False

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class Hotkey:
    """Global R+T chord.  Falls back to Enter in the terminal."""

    def __init__(self, callback):
        self.callback = callback
        self.listener = None
        self._pressed: set[str] = set()
        self._armed = True

    def start(self, enable: bool = True) -> bool:
        if not enable:
            return False
        try:
            from pynput import keyboard
        except ImportError:
            print("⚠ 未安装 pynput，全局热键不可用（可在终端按回车切换录音）")
            return False

        def on_press(key):
            char = getattr(key, "char", None)
            if not char or char.lower() not in ("r", "t"):
                return
            self._pressed.add(char.lower())
            if self._armed and self._pressed == {"r", "t"}:
                self._armed = False
                self.callback()

        def on_release(key):
            char = getattr(key, "char", None)
            if char and char.lower() in ("r", "t"):
                self._pressed.discard(char.lower())
                if not self._pressed:
                    self._armed = True

        try:
            self.listener = keyboard.Listener(on_press=on_press, on_release=on_release)
            self.listener.start()
            return True
        except Exception as exc:  # permission errors surface here on macOS
            print(f"⚠ 无法启用全局热键: {exc}")
            print("  请在 系统设置 → 隐私与安全性 → 辅助功能/输入监控 中勾选终端。")
            return False

    def stop(self) -> None:
        if self.listener is not None:
            try:
                self.listener.stop()
            except Exception:
                pass


class Printer:
    """Print user/assistant transcripts as they stream in."""

    def __init__(self):
        self.role: str | None = None
        self.last = 0.0

    def _newline(self) -> None:
        if self.role is not None:
            print()
            self.role = None

    def add(self, role: str, text: str) -> None:
        if not text:
            return
        if self.role != role:
            self._newline()
            print("用户 ▸ " if role == "user" else "AI   ▸ ", end="", flush=True)
            self.role = role
        print(text, end="", flush=True)
        self.last = time.monotonic()

    def close_if_idle(self) -> None:
        if self.role is not None and time.monotonic() - self.last > 2.0:
            self._newline()

    def newline(self) -> None:
        self._newline()


def build_url(args) -> str:
    if args.url:
        base = args.url
    elif args.workspace_id:
        base = (
            f"wss://{args.workspace_id}.{args.region}.maas.aliyuncs.com"
            "/api-ws/v1/live"
        )
    else:
        base = f"wss://{SHARED_HOST}/api-ws/v1/live"
    sep = "&" if "?" in base else "?"
    return f"{base}{sep}model={MODEL}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Minimal macOS realtime voice agent on Qwen-Audio-Live",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--voice", default="qingyou", help="system voice id")
    parser.add_argument("--instructions", default=DEFAULT_INSTRUCTIONS)
    parser.add_argument("--mic", default=":default", help="ffmpeg avfoundation audio device")
    parser.add_argument("--workspace-id", default=os.environ.get("DASHSCOPE_WORKSPACE_ID", ""))
    parser.add_argument("--region", default=os.environ.get("DASHSCOPE_REGION", "cn-beijing"))
    parser.add_argument("--url", default=os.environ.get("QWEN_AUDIO_URL", ""),
                        help="full WebSocket URL (without ?model=)")
    parser.add_argument("--no-hotkey", action="store_true", help="disable the R+T hotkey")
    parser.add_argument("--no-playback", action="store_true", help="print only, do not play audio")
    parser.add_argument("--barge-in", action="store_true",
                        help="interrupt by speaking over the reply (headphones recommended)")
    parser.add_argument("--barge-threshold", type=float, default=0.12,
                        help="mic RMS that counts as speaking over the reply (with --barge-in)")
    parser.add_argument("--verbose", action="store_true", help="print every server event type")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    def on_signal(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    api_key = os.environ.get(API_KEY_ENV, "").strip()
    if not api_key:
        print(f"❌ 缺少环境变量 {API_KEY_ENV}", file=sys.stderr)
        print(f"   export {API_KEY_ENV}=sk-...   然后重新运行", file=sys.stderr)
        return 2
    tools = ["ffmpeg"] if args.no_playback else ["ffmpeg", "ffplay"]
    for tool in tools:
        if not shutil.which(tool):
            print(f"❌ 找不到 {tool}，请先安装: brew install ffmpeg", file=sys.stderr)
            return 2

    url = build_url(args)
    banner = [
        "",
        "  Qwen-Audio-Live · macOS 实时语音助手",
        f"  模型   : {MODEL}（前台 {FRONT_MODEL}）",
        "  操作   : R+T 停止/恢复录音（恢复时若模型正在说，会立即打断）· Ctrl+C 退出",
        "  提示   : 说完可按 R+T 暂停，等模型答完再按一次继续",
        "─" * 62,
    ]
    print("\n".join(banner), flush=True)

    ws = None
    mic = None
    player = None
    hotkey = None
    usage_seconds = 0.0
    state = {
        "recording": True,
        "suppress": False,
        "suppress_since": 0.0,
        "user_turn": False,
        "last_output": 0.0,
        "loud_frames": 0,
        "running": True,
    }
    printer = Printer()
    commands: queue.Queue[str] = queue.Queue()

    try:
        ws = connect(
            url,
            additional_headers={"Authorization": f"Bearer {api_key}"},
            open_timeout=10,
            close_timeout=2,
            max_size=8 * 1024 * 1024,
        )
        send_event(
            ws,
            "session.update",
            session={
                "model": FRONT_MODEL,
                "modalities": ["text", "audio"],
                "turn_detection": {"type": "duplex"},
                "delegation": {"type": "client"},
                "voice": args.voice,
                "instructions": args.instructions,
            },
        )

        deadline = time.monotonic() + 12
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
                raise RuntimeError(f"服务端拒绝会话配置: {json.dumps(event.get('error'), ensure_ascii=False)}")
            if kind == "session.closed":
                raise RuntimeError("会话在就绪前被关闭")

        mic = Mic(args.mic)
        if not mic.wait_ready():
            detail = "\n".join(mic.errors) or "没有收到音频数据"
            raise RuntimeError(
                f"无法从麦克风 {args.mic} 采集音频：\n{detail}\n"
                "请检查 系统设置 → 隐私与安全性 → 麦克风，并确认终端已获授权。"
            )
        player = Player(enabled=not args.no_playback)

        def interrupt() -> None:
            player.stop()
            now = time.monotonic()
            state["suppress"] = True
            state["suppress_since"] = now
            state["user_turn"] = False
            state["last_output"] = now
            printer.newline()
            print("\n【响应用户打断】", flush=True)

        def assistant_allowed(now: float) -> bool:
            """Drop the interrupted reply; resume only after a new user turn
            and a short quiet gap in the assistant stream."""
            gap = now - state["last_output"]
            state["last_output"] = now
            if not state["suppress"]:
                return True
            if state["user_turn"] and gap >= 0.8:
                state["suppress"] = False
                return True
            return False

        def toggle_recording() -> None:
            if state["recording"]:
                state["recording"] = False
                send_event(ws, "session.input_audio.mute")
                printer.newline()
                print("\n⏸ 已停止录音（再按 R+T 继续）", flush=True)
            else:
                state["recording"] = True
                mic.drain()
                send_event(ws, "session.input_audio.unmute")
                if player.speaking():
                    interrupt()
                printer.newline()
                print("\n▶ 继续录音…", flush=True)

        hotkey = Hotkey(lambda: commands.put("toggle"))
        if hotkey.start(enable=not args.no_hotkey):
            print("⌨ 全局热键 R+T 已启用", flush=True)
        if sys.stdin.isatty() and not args.no_hotkey:
            def enter_loop() -> None:
                while True:
                    try:
                        line = sys.stdin.readline()
                    except Exception:
                        return
                    if not line:
                        return
                    commands.put("toggle")

            threading.Thread(target=enter_loop, daemon=True).start()
            print("⌨ 也可在终端按回车切换录音", flush=True)

        print(f"✅ 会话已就绪 · voice={args.voice}", flush=True)
        print("🎙 录音中，直接说话（按 R+T 暂停）", flush=True)
        print("─" * 62, flush=True)

        while state["running"]:
            try:
                while True:
                    commands.get_nowait()
                    toggle_recording()
            except queue.Empty:
                pass

            # 1) send mic audio, with local barge-in detection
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
                        and not state["suppress"]
                        and player.speaking()
                        and rms_level(frame) > args.barge_threshold
                    ):
                        state["loud_frames"] += 1
                        if state["loud_frames"] >= 4:  # ~80 ms of speech
                            interrupt()
                            state["loud_frames"] = 0
                            break
                    else:
                        state["loud_frames"] = 0
            else:
                mic.drain()

            # 2) receive a few server events (keeps the loop responsive)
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
                    if assistant_allowed(now):
                        player.feed(base64.b64decode(event.get("delta") or ""))
                elif kind == "session.output_transcript.delta":
                    if assistant_allowed(now):
                        printer.add("assistant", event.get("delta") or "")
                elif kind == "session.input_transcript.delta":
                    printer.add("user", event.get("delta") or "")
                    if state["suppress"] and now - state["suppress_since"] > 0.2:
                        state["user_turn"] = True
                elif kind == "session.input_audio.muted":
                    if args.verbose:
                        print("\n[mic muted]", flush=True)
                elif kind == "session.input_audio.unmuted":
                    if args.verbose:
                        print("\n[mic unmuted]", flush=True)
                elif kind == "session.usage.updated":
                    usage_seconds = float(event.get("usage", {}).get("seconds", usage_seconds))
                elif kind == "session.closed":
                    usage_seconds = float(event.get("usage", {}).get("seconds", usage_seconds))
                    reason = event.get("reason", "unknown")
                    print(f"\n\nℹ 会话已关闭（{reason}）", flush=True)
                    state["running"] = False
                    break
                elif kind == "error":
                    print(f"\n❌ 服务端错误: {json.dumps(event.get('error'), ensure_ascii=False)}",
                          file=sys.stderr, flush=True)
                    if event.get("error", {}).get("code") in {
                        "invalid_session_configuration", "invalid_event_state",
                    }:
                        state["running"] = False
                        break
                elif args.verbose and kind:
                    print(f"\n[{kind}]", flush=True)

            if not mic.alive():
                detail = "\n".join(mic.errors) or "ffmpeg 已退出"
                raise RuntimeError(f"麦克风采集中断：\n{detail}")

            # 3) UI / playback housekeeping
            now = time.monotonic()
            printer.close_if_idle()
            if player.proc is not None and player.stdin_open and now - player.last_feed > 1.2:
                player.finish()

    except KeyboardInterrupt:
        print("\n\n👋 结束会话…", flush=True)
    except InvalidStatus as exc:
        status = getattr(getattr(exc, "response", None), "status_code", "?")
        print(f"\n❌ 连接被拒绝（HTTP {status}），请检查 {API_KEY_ENV} 是否有效。",
              file=sys.stderr, flush=True)
        return 1
    except (OSError, TimeoutError, RuntimeError) as exc:
        print(f"\n❌ {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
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
                        usage_seconds = float(event.get("usage", {}).get("seconds", usage_seconds))
                        break
            except Exception:
                pass
            try:
                ws.close()
            except Exception:
                pass
        for resource in (hotkey, player, mic):
            if resource is not None:
                try:
                    resource.stop()
                except Exception:
                    pass
        if usage_seconds:
            print(f"计费时长: {usage_seconds:.1f}s", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
