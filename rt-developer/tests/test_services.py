from __future__ import annotations

import unittest

from rt_agent import services


class ChatClientPayloadTests(unittest.TestCase):
    def _capture(self, client_factory, tools=None):
        captured: dict = {}
        original = services.http_json

        def fake_http_json(url, headers, payload=None, timeout=60.0):
            captured.update(payload or {})
            return {
                "model": "qwen3.8-flash",
                "choices": [{"message": {"content": "ok"}}],
            }

        services.http_json = fake_http_json
        try:
            client = client_factory()
            result = client.complete(
                [{"role": "user", "content": "hi"}], tools=tools
            )
        finally:
            services.http_json = original
        return captured, result

    def test_thinking_disabled_by_default(self) -> None:
        captured, result = self._capture(
            lambda: services.ChatClient(
                "https://example.com/compatible-mode/v1", "k", "qwen3.8-flash"
            )
        )
        self.assertIs(captured["enable_thinking"], False)
        self.assertEqual(result.content, "ok")

    def test_thinking_can_be_enabled(self) -> None:
        captured, _ = self._capture(
            lambda: services.ChatClient(
                "https://example.com/compatible-mode/v1",
                "k",
                "qwen3.8-flash",
                enable_thinking=True,
            )
        )
        self.assertIs(captured["enable_thinking"], True)

    def test_deepseek_uses_thinking_object(self) -> None:
        captured, _ = self._capture(
            lambda: services.ChatClient(
                "https://api.deepseek.com", "k", "deepseek-flash", provider="deepseek"
            )
        )
        self.assertEqual(captured["thinking"], {"type": "disabled"})
        self.assertNotIn("enable_thinking", captured)

    def test_deepseek_thinking_can_be_enabled(self) -> None:
        captured, _ = self._capture(
            lambda: services.ChatClient(
                "https://api.deepseek.com",
                "k",
                "deepseek-flash",
                provider="deepseek",
                enable_thinking=True,
            )
        )
        self.assertEqual(captured["thinking"], {"type": "enabled"})

    def test_tools_payload_still_has_thinking_flag(self) -> None:
        tools = [{"type": "function", "function": {"name": "demo", "parameters": {}}}]
        captured, _ = self._capture(
            lambda: services.ChatClient(
                "https://example.com/compatible-mode/v1",
                "k",
                "qwen3.8-flash",
                enable_thinking=False,
            ),
            tools=tools,
        )
        self.assertIs(captured["enable_thinking"], False)
        self.assertEqual(captured["tools"], tools)
        self.assertEqual(captured["tool_choice"], "auto")


if __name__ == "__main__":
    unittest.main()
