from __future__ import annotations

import unittest

from rt_agent.errors import AgentError
from rt_agent.router import History, Router
from rt_agent.services import ChatResult, Decision, HarnessResult


class FakeDecision:
    def __init__(self, choice: str, confidence: float = 0.9, error: str | None = None):
        self.choice = choice
        self.confidence = confidence
        self.error = error

    def decide(self, text: str) -> Decision:
        if self.error:
            raise AgentError(self.error)
        return Decision(
            choice=self.choice,
            confidence=self.confidence,
            probabilities={self.choice: 1.0},
        )


class FakeChat:
    def __init__(self, responses: list[ChatResult]):
        self.responses = list(responses)
        self.calls: list[list[dict]] = []

    def complete(self, messages, tools=None, timeout=None, max_tokens=None,
                 temperature=None) -> ChatResult:
        self.calls.append([dict(message) for message in messages])
        if not self.responses:
            return ChatResult(content="默认回答")
        return self.responses.pop(0)


class FakeHarness:
    def __init__(self, text: str, returncode: int = 0):
        self.text = text
        self.returncode = returncode
        self.prompts: list[str] = []
        self.cancelled = False

    def run(self, text, cancel_event=None, on_progress=None):
        self.prompts.append(text)
        return HarnessResult(
            text=self.text,
            returncode=self.returncode,
            duration=1.0,
            command=["fake"],
        )

    def cancel_active(self) -> None:
        self.cancelled = True


class FakeTools:
    def __init__(self):
        self.calls: list[tuple[str, dict]] = []

    def schemas(self):
        return [{"type": "function", "function": {"name": "demo", "parameters": {}}}]

    def execute(self, name, arguments, cancel_event=None):
        self.calls.append((name, arguments))
        return "42"

    def cancel_active(self) -> None:
        pass


def make_router(decision, chat=None, harness=None, tools=None, history=None,
                summarize=True) -> Router:
    return Router(
        decision,
        chat or FakeChat([]),
        harness or FakeHarness("done"),
        tools,
        history=history,
        summarize_harness=summarize,
    )


class RouterTests(unittest.TestCase):
    def test_direct_route(self) -> None:
        router = make_router(FakeDecision("direct_reply"))
        result = router.route("你好")
        self.assertEqual(result.decision, "direct_reply")
        self.assertEqual(result.action, "direct")
        self.assertTrue(result.text)

    def test_direct_miss_falls_back_to_llm(self) -> None:
        chat = FakeChat([ChatResult(content="幂等是重复执行结果一致。")])
        router = make_router(FakeDecision("direct_reply"), chat=chat)
        result = router.route("解释一下幂等")
        self.assertEqual(result.decision, "direct_reply")
        self.assertEqual(result.action, "llm")
        self.assertTrue(result.meta.get("direct_fallback"))
        self.assertEqual(len(chat.calls), 1)

    def test_llm_route(self) -> None:
        chat = FakeChat([ChatResult(content="The weather is nice today.")])
        router = make_router(FakeDecision("execute_with_llm"), chat=chat)
        result = router.route("翻译：今天天气不错")
        self.assertEqual(result.action, "llm")
        self.assertEqual(result.text, "The weather is nice today.")
        self.assertEqual(chat.calls[0][0]["role"], "system")
        self.assertTrue(chat.calls[0][0]["content"])

    def test_llm_tool_loop(self) -> None:
        tool_call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "demo", "arguments": '{"x": 1}'},
        }
        chat = FakeChat(
            [
                ChatResult(content="", tool_calls=[tool_call]),
                ChatResult(content="工具返回 42。"),
            ]
        )
        tools = FakeTools()
        router = make_router(FakeDecision("execute_with_llm"), chat=chat, tools=tools)
        result = router.route("查一下")
        self.assertEqual(result.action, "llm")
        self.assertEqual(result.text, "工具返回 42。")
        self.assertEqual(tools.calls, [("demo", {"x": 1})])
        self.assertEqual(chat.calls[1][-1]["role"], "tool")
        self.assertEqual(chat.calls[1][-1]["tool_call_id"], "call_1")

    def test_harness_route_summarizes(self) -> None:
        long_text = "第一行结论。" + "细节。" * 100
        chat = FakeChat([ChatResult(content="已经完成修改并通过测试。")])
        harness = FakeHarness(long_text)
        router = make_router(
            FakeDecision("execute_with_harness"), chat=chat, harness=harness
        )
        result = router.route("实现功能并补测试")
        self.assertEqual(result.action, "harness")
        self.assertEqual(result.text, "已经完成修改并通过测试。")
        self.assertTrue(result.meta["summarized"])
        self.assertEqual(len(chat.calls), 1)

    def test_harness_summary_failure_falls_back(self) -> None:
        class FailingChat(FakeChat):
            def complete(self, *args, **kwargs):
                raise AgentError("summary down")

        harness = FakeHarness("结论。" + "细节" * 100)
        router = make_router(
            FakeDecision("execute_with_harness"), chat=FailingChat([]), harness=harness
        )
        result = router.route("实现功能并补测试")
        self.assertTrue(result.ok)
        self.assertFalse(result.meta["summarized"])
        self.assertIn("结论", result.text)

    def test_history_is_passed_to_llm(self) -> None:
        chat = FakeChat(
            [
                ChatResult(content="The weather is nice today."),
                ChatResult(content="好的，我改用更正式的语气。"),
            ]
        )
        router = make_router(FakeDecision("execute_with_llm"), chat=chat)
        router.route("翻译：今天天气不错")
        router.route("换一种正式的说法")
        second_messages = chat.calls[1]
        self.assertTrue(
            any(
                message["role"] == "assistant" and "weather" in message["content"]
                for message in second_messages
            )
        )
        self.assertTrue(
            any(
                message["role"] == "user" and "翻译" in message["content"]
                for message in second_messages
            )
        )

    def test_harness_receives_context(self) -> None:
        harness = FakeHarness("已完成。")
        router = make_router(FakeDecision("execute_with_harness"), harness=harness)
        router.history = History()
        router.history.add_user("先看一下 README")
        router.history.add_assistant("README 讲的是安装步骤。")
        router.route("继续修一下")
        self.assertIn("对话上下文", harness.prompts[0])
        self.assertIn("继续修一下", harness.prompts[0])

    def test_decision_error_falls_back_to_llm(self) -> None:
        chat = FakeChat([ChatResult(content="回退回答。")])
        router = make_router(FakeDecision("", error="systemone down"), chat=chat)
        result = router.route("解释一下幂等")
        self.assertEqual(result.decision, "execute_with_llm")
        self.assertEqual(result.action, "llm")
        self.assertIn("decision_error", result.meta)

    def test_cancel_request_short_circuits(self) -> None:
        router = make_router(FakeDecision("execute_with_harness"))
        result = router.route("取消")
        self.assertEqual(result.action, "cancel")
        self.assertEqual(result.decision, "cancel")

    def test_empty_input_raises(self) -> None:
        router = make_router(FakeDecision("direct_reply"))
        with self.assertRaises(AgentError):
            router.route("   ")

    def test_harness_failure_with_text_is_not_ok(self) -> None:
        harness = FakeHarness("失败原因", returncode=2)
        router = make_router(
            FakeDecision("execute_with_harness"), harness=harness, summarize=False
        )
        result = router.route("修 bug")
        self.assertFalse(result.ok)
        self.assertIn("失败原因", result.text)


if __name__ == "__main__":
    unittest.main()
