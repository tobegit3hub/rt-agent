"""Speech output for routed results.

The foreground Qwen-Audio-Live model is excellent at listening and turn
detection, but its Client-mode ``commentary.append`` does not reliably trigger
speech once a long task has outlived the front model's turn.  Routed results are
therefore spoken by a dedicated TTS voice (Qwen3-TTS by default, macOS ``say``
as a fallback).  The live session still receives the result as commentary so
the foreground has the right context for the next turn; its audio is muted
while a routed result is being spoken.
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from .errors import AgentError

DEFAULT_TTS_MODEL = "qwen3-tts-flash"
DEFAULT_TTS_VOICE = "Cherry"
DEFAULT_SAY_VOICE = "Tingting"

LogFn = Callable[[str, str], None]


def tts_endpoint(base_url: str) -> str:
    root = base_url.rstrip("/")
    for suffix in ("/compatible-mode/v1", "/api/v1"):
        if root.endswith(suffix):
            root = root[: -len(suffix)]
            break
    return root + "/api/v1/services/aigc/multimodal-generation/generation"


def _language_type(text: str) -> str:
    cjk = sum(1 for char in text if "\u4e00" <= char <= "\u9fff")
    return "Chinese" if cjk >= max(4, len(text) // 10) else "English"


def synthesize_qwen(
    base_url: str,
    key: str,
    text: str,
    *,
    model: str = DEFAULT_TTS_MODEL,
    voice: str = DEFAULT_TTS_VOICE,
    url: str | None = None,
    timeout: float = 45.0,
) -> bytes:
    """Return WAV/MP3 bytes for ``text`` from Qwen3-TTS."""
    endpoint = url or tts_endpoint(base_url)
    payload = {
        "model": model,
        "input": {
            "text": text[:600],
            "voice": voice,
            "language_type": _language_type(text),
        },
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "rt-agent/0.1",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:600]
        raise AgentError(f"TTS HTTP {exc.code}: {detail}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise AgentError(f"TTS 网络错误: {exc}") from None

    try:
        data = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise AgentError(f"TTS 返回了非 JSON 内容: {body[:300]!r}") from None

    audio = (data.get("output") or {}).get("audio") or {}
    encoded = audio.get("data")
    if isinstance(encoded, str) and encoded:
        try:
            return base64.b64decode(encoded)
        except (ValueError, TypeError):
            pass
    audio_url = audio.get("url")
    if not isinstance(audio_url, str) or not audio_url:
        raise AgentError(f"TTS 响应缺少 output.audio.url: {body[:400]!r}")
    try:
        with urllib.request.urlopen(audio_url, timeout=timeout) as response:
            return response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise AgentError(f"下载 TTS 音频失败: {exc}") from None


class TtsPlayer:
    """Synthesize and play one result at a time, with kill-on-barge-in."""

    def __init__(
        self,
        *,
        base_url: str,
        key: str,
        engine: str = "qwen",
        model: str = DEFAULT_TTS_MODEL,
        voice: str = DEFAULT_TTS_VOICE,
        url: str | None = None,
        say_voice: str = DEFAULT_SAY_VOICE,
        enabled: bool = True,
        logger: LogFn | None = None,
        timeout: float = 45.0,
    ):
        self.base_url = base_url
        self.key = key
        self.engine = engine
        self.model = model
        self.voice = voice
        self.url = url
        self.say_voice = say_voice
        self.enabled = enabled and engine != "off"
        self.logger = logger
        self.timeout = timeout
        self._lock = threading.Lock()
        self._proc_lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._temp_path: Path | None = None
        self._generation = 0

    # ---------------------------------------------------------------- status

    def speaking(self) -> bool:
        with self._proc_lock:
            proc = self._proc
            return proc is not None and proc.poll() is None

    def stop(self) -> None:
        with self._proc_lock:
            # Invalidate any synthesis already in flight, even if it has not
            # spawned a player yet.
            self._generation += 1
            proc = self._proc
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                proc.kill()

    # ---------------------------------------------------------------- speak

    def speak(
        self,
        text: str,
        cancel_event: threading.Event | None = None,
        wait_for_quiet: Callable[[], bool] | None = None,
    ) -> bool:
        text = (text or "").strip()
        if not self.enabled or not text:
            return False
        with self._lock:
            with self._proc_lock:
                token = self._generation
            if wait_for_quiet is not None:
                self._wait_for_quiet(wait_for_quiet, cancel_event)
                if token != self._generation:
                    return False

            audio: bytes | None = None
            if self.engine == "qwen":
                try:
                    audio = synthesize_qwen(
                        self.base_url,
                        self.key,
                        text,
                        model=self.model,
                        voice=self.voice,
                        url=self.url,
                        timeout=self.timeout,
                    )
                except AgentError as exc:
                    self._log(f"Qwen TTS 失败，回退到 say: {str(exc)[:200]}", "⚠")

            if token != self._generation:
                return False
            if audio:
                return self._play_audio(audio, cancel_event, token)
            if shutil.which("say"):
                return self._play_say(text, cancel_event, token)
            self._log("没有可用的 TTS 引擎（Qwen TTS 失败且缺少 say）", "⚠")
            return False

    def _wait_for_quiet(self, wait_for_quiet: Callable[[], bool],
                        cancel_event: threading.Event | None) -> None:
        deadline = time.monotonic() + 3.0
        while wait_for_quiet():
            if cancel_event is not None and cancel_event.is_set():
                return
            if time.monotonic() > deadline:
                return
            time.sleep(0.05)

    def _play_audio(self, audio: bytes, cancel_event: threading.Event | None,
                    token: int) -> bool:
        suffix = ".wav" if audio[:4] == b"RIFF" else ".mp3"
        handle = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)  # noqa: SIM115
        path = Path(handle.name)
        try:
            handle.write(audio)
            handle.close()
            with self._proc_lock:
                self._temp_path = path
            return self._run_player(path, cancel_event, token)
        finally:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            with self._proc_lock:
                self._temp_path = None

    def _run_player(self, path: Path, cancel_event: threading.Event | None,
                    token: int) -> bool:
        if shutil.which("ffplay"):
            argv = [
                "ffplay", "-hide_banner", "-loglevel", "error", "-nodisp",
                "-autoexit", str(path),
            ]
        elif shutil.which("afplay"):
            argv = ["afplay", str(path)]
        else:
            self._log("找不到 ffplay/afplay，无法播放 TTS 音频", "⚠")
            return False
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with self._proc_lock:
            self._proc = proc
        try:
            while proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    self.stop()
                    return False
                if token != self._generation:
                    self.stop()
                    return False
                time.sleep(0.05)
            return proc.returncode == 0 and token == self._generation
        finally:
            with self._proc_lock:
                self._proc = None

    def _play_say(self, text: str, cancel_event: threading.Event | None,
                  token: int) -> bool:
        argv = ["say"]
        if self.say_voice:
            argv.extend(["-v", self.say_voice])
        argv.append(text[:600])
        try:
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            self._log(f"say 启动失败: {exc}", "⚠")
            return False
        with self._proc_lock:
            self._proc = proc
        try:
            while proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    self.stop()
                    return False
                if token != self._generation:
                    self.stop()
                    return False
                time.sleep(0.05)
            return proc.returncode == 0 and token == self._generation
        finally:
            with self._proc_lock:
                self._proc = None

    def close(self) -> None:
        self.stop()
        with self._proc_lock:
            path = self._temp_path
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

    def _log(self, message: str, prefix: str = "·") -> None:
        if self.logger is not None:
            self.logger(message, prefix)
