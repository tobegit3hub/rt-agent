from __future__ import annotations

import json
import unittest

from rt_agent.protocol import (
    extract_delegation,
    first_sentence,
    harness_result,
    is_cancel_request,
    is_harness_request,
    normalize_task,
    sanitize_speech,
)


class DelegationTests(unittest.TestCase):
    def test_arguments_request_wins(self) -> None:
        event = {
            "type": "session.delegation.created",
            "event_id": "evt_1",
            "delegation_id": "delegate_1",
            "summary": "将今天天气不错翻译成英文",
            "arguments": json.dumps({"request": "把今天天气不错翻译成英文"}),
            "context": {"messages": []},
        }
        delegation = extract_delegation(event)
        self.assertIsNotNone(delegation)
        assert delegation is not None
        self.assertEqual(delegation.delegation_id, "delegate_1")
        self.assertEqual(delegation.text, "把今天天气不错翻译成英文")
        self.assertTrue(delegation.key)

    def test_context_user_text_wins_over_summary(self) -> None:
        event = {
            "type": "session.delegation.created",
            "delegation_id": "delegate_5",
            "summary": "准备一段自然随和的自我介绍",
            "arguments": json.dumps({"request": "准备一段自然随和的自我介绍"}),
            "context": {
                "messages": [
                    {"role": "user", "content": "介绍一下你自己。"},
                ]
            },
        }
        delegation = extract_delegation(event)
        assert delegation is not None
        self.assertEqual(delegation.text, "介绍一下你自己。")
        self.assertEqual(delegation.summary, "准备一段自然随和的自我介绍")

    def test_summary_fallback(self) -> None:
        event = {
            "type": "session.delegation.created",
            "delegation_id": "delegate_2",
            "summary": "检查库存",
        }
        delegation = extract_delegation(event)
        assert delegation is not None
        self.assertEqual(delegation.text, "检查库存")

    def test_context_user_message_fallback(self) -> None:
        event = {
            "type": "session.delegation.created",
            "delegation_id": "delegate_3",
            "summary": "",
            "arguments": "{}",
            "context": {
                "messages": [
                    {"role": "assistant", "content": "你好"},
                    {"role": "user", "content": "帮我查一下订单"},
                ]
            },
        }
        delegation = extract_delegation(event)
        assert delegation is not None
        self.assertEqual(delegation.text, "帮我查一下订单")

    def test_unrelated_event(self) -> None:
        self.assertIsNone(extract_delegation({"type": "session.updated"}))

    def test_empty_task_is_rejected(self) -> None:
        event = {
            "type": "session.delegation.created",
            "delegation_id": "delegate_4",
            "summary": "",
            "arguments": "{}",
            "context": {"messages": []},
        }
        self.assertIsNone(extract_delegation(event))


class CancelTests(unittest.TestCase):
    def test_plain_cancel(self) -> None:
        for text in ("取消", "停止", "停一下", "别做了", "算了", "cancel", "stop it"):
            self.assertTrue(is_cancel_request(text), text)

    def test_cancel_with_object(self) -> None:
        self.assertTrue(is_cancel_request("取消刚才那个任务"))
        self.assertTrue(is_cancel_request("停止当前任务"))

    def test_normal_sentence_is_not_cancel(self) -> None:
        self.assertFalse(is_cancel_request("停止按钮为什么没反应"))
        self.assertFalse(is_cancel_request("取消订单后多久退款"))
        self.assertFalse(is_cancel_request("帮我写一个停止信号的处理函数"))


class HarnessRequestTests(unittest.TestCase):
    def test_explicit_requests(self) -> None:
        for text in (
            "用 harness 修一下这个 bug",
            "使用 harness 模块创建新项目",
            "交给执行代理处理",
            "use the harness to refactor",
        ):
            self.assertTrue(is_harness_request(text), text)

    def test_questions_are_not_requests(self) -> None:
        for text in ("harness 是什么", "harness 模块怎么用", "解释一下 harness"):
            self.assertFalse(is_harness_request(text), text)


class SanitizeTests(unittest.TestCase):
    def test_markdown_flattened(self) -> None:
        text = "## 结论\n\n- **已经**完成 `foo.py` 的修改\n- 详见 [文档](https://example.com)\n"
        speech = sanitize_speech(text)
        self.assertNotIn("##", speech)
        self.assertNotIn("**", speech)
        self.assertNotIn("`", speech)
        self.assertIn("foo.py", speech)
        self.assertIn("文档", speech)

    def test_code_fence_dropped(self) -> None:
        speech = sanitize_speech("结果如下：\n```python\nprint(1)\n```\n已经修复。")
        self.assertNotIn("print(1)", speech)
        self.assertIn("代码内容已省略", speech)
        self.assertIn("已经修复", speech)

    def test_clip_at_sentence_boundary(self) -> None:
        speech = sanitize_speech("第一句。" + "很长的内容" * 200, limit=60)
        self.assertLessEqual(len(speech), 62)
        self.assertTrue(speech.endswith("……"))

    def test_empty(self) -> None:
        self.assertEqual(sanitize_speech(""), "")

    def test_ansi_removed(self) -> None:
        self.assertEqual(sanitize_speech("\x1b[31m红色\x1b[0m"), "红色")

    def test_underscores_in_filenames_are_preserved(self) -> None:
        self.assertIn("voice_api.py", sanitize_speech("修改了 `voice_api.py`"))


class HarnessParsingTests(unittest.TestCase):
    def test_final_event(self) -> None:
        stdout = "\n".join(
            [
                json.dumps({"type": "status", "phase": "turn_start", "turn": 1}),
                json.dumps({"type": "text", "text": "中间"}),
                json.dumps({"type": "final", "text": "最终答案"}),
            ]
        )
        self.assertEqual(harness_result(stdout), "最终答案")

    def test_text_chunks_fallback(self) -> None:
        stdout = "\n".join(
            [
                json.dumps({"type": "text", "text": "你"}),
                json.dumps({"type": "text", "text": "好"}),
            ]
        )
        self.assertEqual(harness_result(stdout), "你好")

    def test_plain_stdout(self) -> None:
        self.assertEqual(harness_result("plain output\n"), "plain output")

    def test_first_sentence(self) -> None:
        self.assertEqual(first_sentence("第一步完成。第二步继续。", 80), "第一步完成。")

    def test_normalize_task(self) -> None:
        self.assertEqual(normalize_task(" 你好，世界！"), normalize_task("你好世界"))


if __name__ == "__main__":
    unittest.main()
