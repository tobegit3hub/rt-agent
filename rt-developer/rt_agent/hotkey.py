"""Global R+T hotkey, with a terminal Enter fallback."""

from __future__ import annotations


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
        except Exception as exc:  # noqa: BLE001 - permission errors surface here on macOS
            print(f"⚠ 无法启用全局热键: {exc}")
            print("  请在 系统设置 → 隐私与安全性 → 辅助功能/输入监控 中勾选终端。")
            return False

    def stop(self) -> None:
        if self.listener is not None:
            try:
                self.listener.stop()
            except Exception:  # noqa: BLE001, S110 - best-effort shutdown
                pass
