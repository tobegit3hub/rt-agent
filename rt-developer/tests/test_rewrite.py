from __future__ import annotations

import unittest

from rt_agent.errors import AgentError
from rt_agent.rewrite import TextRewriter, build_messages, clean_output
from rt_agent.services import ChatResult


class FakeClient:
    def __init__(self, result: ChatResult):
        self.result = result
        self.calls: list[list[dict]] = []

    def complete(self, messages, **kwargs) -> ChatResult:
        self.calls.append([dict(message) for message in messages])
        return self.result


class CleanOutputTests(unittest.TestCase):
    def test_label_removed(self) -> None:
        self.assertEqual(clean_output("整理后：请提供报告。"), "请提供报告。")

    def test_quotes_removed(self) -> None:
        self.assertEqual(clean_output("“请提供报告。”"), "请提供报告。")

    def test_code_fence_removed(self) -> None:
        self.assertEqual(clean_output("```\n请提供报告。\n```"), "请提供报告。")

    def test_empty(self) -> None:
        self.assertEqual(clean_output("   "), "")


class TextRewriterTests(unittest.TestCase):
    def test_rewrite_returns_clean_text(self) -> None:
        client = FakeClient(ChatResult(content="整理后：请今天下班前提供报告。", finish_reason="stop"))
        rewriter = TextRewriter(client, max_tokens=256)
        self.assertEqual(rewriter.rewrite("那个报告今天下班前给我"), "请今天下班前提供报告。")
        self.assertEqual(client.calls[0][0]["role"], "system")

    def test_truncated_output_is_an_error(self) -> None:
        client = FakeClient(ChatResult(content="半句话", finish_reason="length"))
        rewriter = TextRewriter(client)
        with self.assertRaises(AgentError):
            rewriter.rewrite("很长的话")

    def test_empty_output_is_an_error(self) -> None:
        client = FakeClient(ChatResult(content="   ", finish_reason="stop"))
        rewriter = TextRewriter(client)
        with self.assertRaises(AgentError):
            rewriter.rewrite("你好")

    def test_build_messages_includes_user_input(self) -> None:
        messages = build_messages("现在几点")
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("现在几点", messages[1]["content"])


if __name__ == "__main__":
    unittest.main()
