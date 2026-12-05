from __future__ import annotations

import random
import unittest
from datetime import UTC, datetime

from rt_agent.direct import direct_reply


class DirectReplyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = random.Random(7)

    def reply(self, text: str, now: datetime | None = None):
        return direct_reply(text, now=now, rng=self.rng)

    def test_greeting(self) -> None:
        result = self.reply("你好")
        self.assertIsNotNone(result)
        self.assertEqual(result.rule, "greeting")

    def test_greeting_with_particle(self) -> None:
        self.assertEqual(self.reply("你好呀！").rule, "greeting")

    def test_thanks(self) -> None:
        self.assertEqual(self.reply("谢谢你").rule, "thanks")

    def test_identity(self) -> None:
        result = self.reply("介绍一下你自己")
        self.assertIsNotNone(result)
        self.assertIn("语音助手", result.text)

    def test_ack(self) -> None:
        self.assertEqual(self.reply("好的").rule, "ack")

    def test_time_uses_injected_clock(self) -> None:
        result = self.reply("现在几点", now=datetime(2026, 12, 5, 13, 49, tzinfo=UTC))
        self.assertIsNotNone(result)
        self.assertEqual(result.text, "现在是 13:49。")

    def test_time_with_particle(self) -> None:
        result = self.reply("现在几点了？")
        self.assertIsNotNone(result)
        self.assertEqual(result.rule, "time")

    def test_polite_time_prefix(self) -> None:
        result = self.reply("请问现在几点")
        self.assertIsNotNone(result)
        self.assertEqual(result.rule, "time")

    def test_date(self) -> None:
        result = self.reply("今天星期几", now=datetime(2026, 12, 5, 9, 0, tzinfo=UTC))
        self.assertIsNotNone(result)
        self.assertIn("12 月 5 日", result.text)
        self.assertIn("星期六", result.text)

    def test_miss_returns_none(self) -> None:
        self.assertIsNone(self.reply("解释一下幂等"))

    def test_cancel_is_not_a_direct_reply(self) -> None:
        self.assertIsNone(self.reply("取消"))


if __name__ == "__main__":
    unittest.main()
