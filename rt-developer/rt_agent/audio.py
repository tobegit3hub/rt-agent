"""macOS microphone capture and speaker playback (ffmpeg / ffplay).

PCM contract:
    input  16 kHz, 16-bit, mono, 20 ms frames
    output 24 kHz, 16-bit, mono
"""

from __future__ import annotations

import queue
import shutil
import subprocess
import threading
import time
from collections import deque

IN_RATE = 16_000
OUT_RATE = 24_000
FRAME_MS = 20
FRAME_BYTES = IN_RATE * 2 * FRAME_MS // 1000  # 640 bytes
SILENCE = bytes(FRAME_BYTES)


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


class Player:
    """Stream PCM16 mono 24 kHz into ffplay, which uses the default output."""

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
            assert self.proc is not None and self.proc.stdin is not None
            self.proc.stdin.write(pcm)
            self.proc.stdin.flush()
        except (BrokenPipeError, ValueError, OSError, AssertionError):
            self._spawn()
            try:
                assert self.proc is not None and self.proc.stdin is not None
                self.proc.stdin.write(pcm)
                self.proc.stdin.flush()
            except (BrokenPipeError, ValueError, OSError, AssertionError):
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
                if self.proc.stdin is not None:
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

    def __init__(self, device: str = ":default"):
        self.device = device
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
        assert self.proc.stdout is not None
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
        assert self.proc.stderr is not None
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


class FileMic:
    """Replay a 16 kHz PCM file in real time, for smoke tests without a mic."""

    def __init__(self, path: str | object, silence_seconds: float = 3.0):
        from pathlib import Path

        source = Path(path) if not isinstance(path, Path) else path
        data = source.read_bytes() + bytes(int(IN_RATE * 2 * silence_seconds))
        self.frames: queue.Queue[bytes] = queue.Queue(maxsize=200)
        self._stopped = threading.Event()
        self._finished = threading.Event()
        self._data = data
        threading.Thread(target=self._pump, daemon=True).start()

    @property
    def finished(self) -> bool:
        return self._finished.is_set()

    def _pump(self) -> None:
        started = time.monotonic()
        index = 0
        while not self._stopped.is_set():
            offset = index * FRAME_BYTES
            if offset >= len(self._data):
                self._finished.set()
                return
            delay = started + index * FRAME_MS / 1000.0 - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            frame = self._data[offset : offset + FRAME_BYTES]
            try:
                self.frames.put_nowait(frame)
            except queue.Full:
                try:
                    self.frames.get_nowait()
                except queue.Empty:
                    pass
            index += 1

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
        return not self._stopped.is_set() and not self._finished.is_set()

    def wait_ready(self, timeout: float = 4.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.frames.empty():
                return True
            time.sleep(0.02)
        return False

    def stop(self) -> None:
        self._stopped.set()


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def ffplay_available() -> bool:
    return shutil.which("ffplay") is not None
