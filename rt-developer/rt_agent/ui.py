"""Terminal presentation helpers."""

from __future__ import annotations

import threading
import time


class Printer:
    """Print user/assistant transcripts as they stream in."""

    def __init__(self):
        self.role: str | None = None
        self.last = 0.0
        self._lock = threading.RLock()

    def _newline_locked(self) -> None:
        if self.role is not None:
            print()
            self.role = None

    def add(self, role: str, text: str) -> None:
        if not text:
            return
        with self._lock:
            if self.role != role:
                self._newline_locked()
                print("用户 ▸ " if role == "user" else "AI   ▸ ", end="", flush=True)
                self.role = role
            print(text, end="", flush=True)
            self.last = time.monotonic()

    def close_if_idle(self) -> None:
        with self._lock:
            if self.role is not None and time.monotonic() - self.last > 2.0:
                self._newline_locked()

    def newline(self) -> None:
        with self._lock:
            self._newline_locked()

    def log(self, message: str, prefix: str = "·") -> None:
        with self._lock:
            self._newline_locked()
            print(f"{prefix} {message}", flush=True)


def banner(lines: list[str]) -> None:
    print("\n".join(["", *lines, "─" * 62]), flush=True)
