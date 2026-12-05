from __future__ import annotations

import unittest

from rt_agent.errors import AgentError, ToolLoopExhausted
from rt_agent.router import (
    ESCALATE_ANNOUNCEMENTS,
    EXECUTE_ANNOUNCEMENTS,
    HARNESS_ANNOUNCEMENTS,
    History,
    Router,
)
from rt_agent.services import ChatResult, Decision, HarnessResult


class FakeDecision:
    def __init__(self, choice: str, confidence: float = 0.9,
                 error: str | None = None, rewrite_p: float = 0.95):
        self.choice = choice
        self.confidence = confidence
        self.error = error
        self.rewrite_p = rewrite_p

    def rewrite_probability(self, text: str) -> float:
        return self.rewrite_p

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


class FakeRewriter:
    def __init__(self, rewritten: str):
        self.rewritten = rewritten
        self.inputs: list[str] = []

    def rewrite(self, text: str) -> str:
        self.inputs.append(text)
        return self.rewritten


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


class AlwaysToolChat(FakeChat):
    def complete(self, messages, tools=None, timeout=None, max_tokens=None,
                 temperature=None):
        self.calls.append([dict(message) for message in messages])
        return ChatResult(
            content="",
            tool_calls=[
                {
                    "id": f"call_{len(self.calls)}",
                    "type": "function",
                    "function": {"name": "demo", "arguments": "{}"},
                }
            ],
        )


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


def make_router(decision, execute=None, harness=None, tools=None,
                history=None, summarize=True, harness_enabled=True,
                rewriter=None, trace=lambda _msg: None,
                announce_enabled=True) -> Router:
    return Router(
        decision,
        execute or FakeChat([]),
        harness or FakeHarness("done"),
        tools,
        history=history,
        summarize_harness=summarize,
        harness_enabled=harness_enabled,
        rewriter=rewriter,
        trace=trace,
        announce_enabled=announce_enabled,
    )


class RouterTests(unittest.TestCase):
    def test_direct_route(self) -> None:
        router = make_router(FakeDecision("direct_reply"))
        result = router.route("你好")
        self.assertEqual(result.decision, "direct_reply")
        self.assertEqual(result.action, "direct")
        self.assertTrue(result.text)

    def test_direct_miss_waits_for_original_voice(self) -> None:
        execute = FakeChat([ChatResult(content="不应该调用大模型。")])
        router = make_router(FakeDecision("direct_reply"), execute=execute)
        result = router.route("解释一下幂等")
        self.assertEqual(result.decision, "direct_reply")
        self.assertEqual(result.action, "direct")
        self.assertEqual(result.text, "")
        self.assertTrue(result.meta.get("direct_wait"))
        self.assertEqual(execute.calls, [])

    def test_early_direct_skips_rewrite_and_decision(self) -> None:
        class ExplodingDecision:
            def decide(self, text):
                raise AssertionError("decision model must not be called")

        rewriter = FakeRewriter("不应该调用改写")
        router = Router(
            ExplodingDecision(),
            FakeChat([]),
            None,
            rewriter=rewriter,
            trace=lambda _msg: None,
        )
        result = router.route("现在几点")
        self.assertEqual(result.decision, "direct_reply")
        self.assertEqual(result.action, "direct")
        self.assertEqual(result.meta.get("rule"), "time")
        self.assertTrue(result.meta.get("local_only"))
        self.assertEqual(rewriter.inputs, [])

    def test_rewrite_is_skipped_below_threshold(self) -> None:
        rewriter = FakeRewriter("不应该调用改写")
        trace: list[str] = []
        execute = FakeChat([ChatResult(content="幂等是……")])
        router = make_router(
            FakeDecision("execute_with_llm", rewrite_p=0.1),
            execute=execute,
            rewriter=rewriter,
            trace=trace.append,
        )
        result = router.route("那个，解释一下幂等")
        self.assertEqual(result.text, "幂等是……")
        self.assertEqual(rewriter.inputs, [])
        self.assertTrue(any("低于阈值" in message for message in trace))

    def test_rewrite_decision_failure_uses_original(self) -> None:
        class FailingRewriteDecision(FakeDecision):
            def rewrite_probability(self, text: str) -> float:
                raise AgentError("rewrite decision down")

        rewriter = FakeRewriter("不应改写")
        trace: list[str] = []
        router = make_router(
            FailingRewriteDecision("execute_with_llm"),
            execute=FakeChat([ChatResult(content="原文回答")]),
            rewriter=rewriter,
            trace=trace.append,
        )
        result = router.route("那个，解释一下幂等")
        self.assertEqual(result.text, "原文回答")
        self.assertEqual(rewriter.inputs, [])
        self.assertTrue(any("判定失败" in message for message in trace))

    def test_rewrite_is_used_for_decision_and_traced(self) -> None:
        rewriter = FakeRewriter("请解释幂等。")
        trace: list[str] = []
        router = make_router(
            FakeDecision("execute_with_llm"),
            execute=FakeChat([ChatResult(content="幂等是……")]),
            rewriter=rewriter,
            trace=trace.append,
        )
        result = router.route("那个，解释一下幂等")
        self.assertEqual(rewriter.inputs, ["那个，解释一下幂等"])
        self.assertIn("[rewrite] 原文: 那个，解释一下幂等", trace)
        self.assertIn("[rewrite] 改写: 请解释幂等。", trace)
        self.assertEqual(result.text, "幂等是……")

    def test_direct_rules_use_original_wording(self) -> None:
        rewriter = FakeRewriter("请问现在具体是几点钟？")
        router = make_router(
            FakeDecision("direct_reply"), rewriter=rewriter, trace=lambda _msg: None
        )
        result = router.route("现在几点")
        self.assertEqual(result.action, "direct")
        self.assertEqual(result.meta.get("rule"), "time")

    def test_conversation_routes_to_execute(self) -> None:
        execute = FakeChat([ChatResult(content="幂等是重复执行结果一致。")])
        tools = FakeTools()
        router = make_router(
            FakeDecision("execute_with_llm"), execute=execute, tools=tools
        )
        result = router.route("解释一下幂等")
        self.assertEqual(result.decision, "execute_with_llm")
        self.assertEqual(result.action, "execute")
        self.assertEqual(result.text, "幂等是重复执行结果一致。")
        self.assertEqual(execute.calls[0][0]["role"], "system")
        self.assertIn("后台执行模型", execute.calls[0][0]["content"])

    def test_execute_route_uses_tools(self) -> None:
        execute = FakeChat([ChatResult(content="已经修改并验证。")])
        router = make_router(
            FakeDecision("execute_with_llm"), execute=execute, tools=FakeTools()
        )
        result = router.route("给函数加参数校验")
        self.assertEqual(result.decision, "execute_with_llm")
        self.assertEqual(result.action, "execute")
        self.assertEqual(result.text, "已经修改并验证。")
        self.assertEqual(execute.calls[0][0]["role"], "system")
        self.assertIn("后台执行模型", execute.calls[0][0]["content"])

    def test_llm_tool_loop(self) -> None:
        tool_call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "demo", "arguments": '{"x": 1}'},
        }
        execute = FakeChat(
            [
                ChatResult(content="", tool_calls=[tool_call]),
                ChatResult(content="工具返回 42。"),
            ]
        )
        tools = FakeTools()
        router = make_router(
            FakeDecision("execute_with_llm"), execute=execute, tools=tools
        )
        result = router.route("查一下")
        self.assertEqual(result.action, "execute")
        self.assertEqual(result.text, "工具返回 42。")
        self.assertEqual(tools.calls, [("demo", {"x": 1})])
        self.assertEqual(execute.calls[1][-1]["role"], "tool")
        self.assertEqual(execute.calls[1][-1]["tool_call_id"], "call_1")

    def test_harness_route_summarizes(self) -> None:
        long_text = "第一行结论。" + "细节。" * 100
        execute = FakeChat([ChatResult(content="已经完成修改并通过测试。")])
        harness = FakeHarness(long_text)
        router = make_router(
            FakeDecision("execute_with_harness"), execute=execute, harness=harness
        )
        result = router.route("实现功能并补测试")
        self.assertEqual(result.action, "harness")
        self.assertEqual(result.text, "已经完成修改并通过测试。")
        self.assertTrue(result.meta["summarized"])
        self.assertEqual(len(execute.calls), 1)

    def test_short_harness_result_skips_summary(self) -> None:
        harness = FakeHarness("已完成，测试全部通过。")
        execute = FakeChat([])
        router = make_router(
            FakeDecision("execute_with_harness"), execute=execute, harness=harness
        )
        result = router.route("修一下这个 bug")
        self.assertEqual(result.action, "harness")
        self.assertIn("测试全部通过", result.text)
        self.assertFalse(result.meta["summarized"])
        self.assertEqual(execute.calls, [])

    def test_harness_summary_failure_falls_back(self) -> None:
        class FailingChat(FakeChat):
            def complete(self, *args, **kwargs):
                raise AgentError("summary down")

        harness = FakeHarness("结论。" + "细节" * 100)
        router = make_router(
            FakeDecision("execute_with_harness"), execute=FailingChat([]), harness=harness
        )
        result = router.route("实现功能并补测试")
        self.assertTrue(result.ok)
        self.assertFalse(result.meta["summarized"])
        self.assertIn("结论", result.text)

    def test_history_is_passed_to_llm(self) -> None:
        execute = FakeChat(
            [
                ChatResult(content="The weather is nice today."),
                ChatResult(content="好的，我改用更正式的语气。"),
            ]
        )
        router = make_router(FakeDecision("execute_with_llm"), execute=execute)
        router.route("翻译：今天天气不错")
        router.route("换一种正式的说法")
        second_messages = execute.calls[1]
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
        execute = FakeChat([ChatResult(content="回退回答。")])
        router = make_router(FakeDecision("", error="systemone down"), execute=execute)
        result = router.route("解释一下幂等")
        self.assertEqual(result.decision, "execute_with_llm")
        self.assertEqual(result.action, "execute")
        self.assertIn("decision_error", result.meta)

    def test_announces_before_execute(self) -> None:
        execute = FakeChat([ChatResult(content="完成")])
        router = make_router(FakeDecision("execute_with_llm"), execute=execute)
        calls: list[str] = []
        result = router.route(
            "给函数加参数校验",
            announce=lambda text, event: calls.append(text) or True,
        )
        self.assertEqual(result.action, "execute")
        self.assertIn(calls[0], EXECUTE_ANNOUNCEMENTS)

    def test_announces_before_harness(self) -> None:
        harness = FakeHarness("harness 完成")
        router = make_router(
            FakeDecision("execute_with_harness"), harness=harness
        )
        calls: list[str] = []
        result = router.route(
            "跨模块重构整个项目",
            announce=lambda text, event: calls.append(text) or True,
        )
        self.assertEqual(result.action, "harness")
        self.assertIn(calls[0], HARNESS_ANNOUNCEMENTS)

    def test_announcement_phrases_vary(self) -> None:
        self.assertGreaterEqual(len(EXECUTE_ANNOUNCEMENTS), 3)
        execute = FakeChat([ChatResult(content="完成一"), ChatResult(content="完成二")])
        router = make_router(FakeDecision("execute_with_llm"), execute=execute)
        calls: list[str] = []
        announce = lambda text, event: calls.append(text) or True
        router.route("给函数加参数校验", announce=announce)
        router.route("修一下这个 bug", announce=announce)
        self.assertIn(calls[0], EXECUTE_ANNOUNCEMENTS)
        self.assertIn(calls[1], EXECUTE_ANNOUNCEMENTS)
        self.assertNotEqual(calls[0], calls[1])

    def test_announce_can_be_disabled(self) -> None:
        execute = FakeChat([ChatResult(content="完成")])
        router = make_router(
            FakeDecision("execute_with_llm"),
            execute=execute,
            announce_enabled=False,
        )
        calls: list[str] = []
        router.route(
            "给函数加参数校验",
            announce=lambda text, event: calls.append(text) or True,
        )
        self.assertEqual(calls, [])

    def test_direct_reply_does_not_announce(self) -> None:
        router = make_router(FakeDecision("direct_reply"))
        calls: list[str] = []
        router.route(
            "你好",
            announce=lambda text, event: calls.append(text) or True,
        )
        self.assertEqual(calls, [])

    def test_default_tool_step_limit_is_50(self) -> None:
        router = Router(FakeDecision("execute_with_llm"), FakeChat([]), None)
        self.assertEqual(router.max_tool_steps, 50)

    def test_workspace_is_in_execute_session_prompt(self) -> None:
        router = Router(
            FakeDecision("execute_with_llm"),
            FakeChat([]),
            None,
            workspace="/tmp/my-project",
        )
        self.assertIn("/tmp/my-project", router.execute_session.messages[0]["content"])

    def test_execute_session_is_reused_across_turns(self) -> None:
        execute = FakeChat(
            [ChatResult(content="第一个回答。"), ChatResult(content="第二个回答。")]
        )
        router = make_router(FakeDecision("execute_with_llm"), execute=execute)
        first = router.route("第一个问题")
        second = router.route("继续刚才的话题")
        self.assertEqual(first.meta["execute_session"], router.execute_session_id)
        self.assertEqual(second.meta["execute_session"], router.execute_session_id)
        self.assertEqual(first.meta["execute_session"], second.meta["execute_session"])
        second_messages = execute.calls[1]
        roles = [message.get("role") for message in second_messages]
        self.assertEqual(roles, ["system", "user", "assistant", "user"])
        self.assertEqual(second_messages[1]["content"], "第一个问题")
        self.assertEqual(second_messages[2]["content"], "第一个回答。")
        self.assertEqual(second_messages[3]["content"], "继续刚才的话题")

    def test_execute_without_deepseek_key_raises(self) -> None:
        router = Router(
            FakeDecision("execute_with_llm"),
            None,
            FakeHarness("done"),
            tools=FakeTools(),
        )
        with self.assertRaises(AgentError):
            router.route("给函数加参数校验")

    def test_execute_escalates_to_harness_when_steps_run_out(self) -> None:
        execute = AlwaysToolChat([])
        harness = FakeHarness("harness 完成")
        router = Router(
            FakeDecision("execute_with_llm"),
            execute,
            harness,
            FakeTools(),
            summarize_harness=False,
            max_tool_steps=2,
            harness_enabled=True,
            trace=lambda _msg: None,
        )
        announce_calls: list[str] = []
        result = router.route(
            "创建一个多模块项目",
            announce=lambda text, event: announce_calls.append(text) or True,
        )
        self.assertEqual(result.action, "harness")
        self.assertEqual(result.decision, "execute_with_harness")
        self.assertTrue(result.meta["escalated"])
        self.assertTrue(
            any(phrase in ESCALATE_ANNOUNCEMENTS for phrase in announce_calls)
        )
        self.assertEqual(result.meta["original_decision"], "execute_with_llm")
        self.assertIn("harness 完成", result.text)
        self.assertIn("聚焦修改", harness.prompts[0])
        self.assertIn("聚焦修改尝试", result.detail)

    def test_execute_can_disable_escalation(self) -> None:
        router = Router(
            FakeDecision("execute_with_llm"),
            AlwaysToolChat([]),
            FakeHarness("done"),
            FakeTools(),
            summarize_harness=False,
            max_tool_steps=1,
            escalate_to_harness=False,
            harness_enabled=True,
        )
        with self.assertRaises(ToolLoopExhausted):
            router.route("创建一个多模块项目")

    def test_low_confidence_harness_falls_back_to_execute(self) -> None:
        harness = FakeHarness("不应该调用 harness")
        execute = FakeChat([ChatResult(content="DeepSeek 完成")])
        router = make_router(
            FakeDecision("execute_with_harness", confidence=0.3),
            execute=execute,
            harness=harness,
            harness_enabled=True,
        )
        result = router.route("实现一个新功能")
        self.assertEqual(result.action, "execute")
        self.assertEqual(result.meta.get("harness_fallback"), "low_confidence")
        self.assertEqual(harness.prompts, [])
        self.assertTrue(execute.calls)

    def test_explicit_harness_request_forces_harness(self) -> None:
        harness = FakeHarness("harness 完成")
        execute = FakeChat([ChatResult(content="不应该走 execute")])
        router = make_router(
            FakeDecision("execute_with_llm"),
            execute=execute,
            harness=harness,
            harness_enabled=True,
        )
        result = router.route("用 harness 创建一个新模块")
        self.assertEqual(result.action, "harness")
        self.assertEqual(result.decision, "execute_with_harness")
        self.assertTrue(result.meta.get("explicit_harness"))
        self.assertTrue(harness.prompts)
        self.assertEqual(execute.calls, [])

    def test_explicit_harness_request_with_disabled_backend_uses_execute(self) -> None:
        harness = FakeHarness("不应该调用 harness")
        execute = FakeChat([ChatResult(content="DeepSeek 完成")])
        router = make_router(
            FakeDecision("execute_with_llm"),
            execute=execute,
            harness=harness,
            harness_enabled=False,
        )
        result = router.route("用 harness 创建一个新模块")
        self.assertEqual(result.action, "execute")
        self.assertEqual(result.decision, "execute_with_harness")
        self.assertTrue(result.meta.get("harness_disabled"))
        self.assertTrue(result.meta.get("explicit_harness"))
        self.assertEqual(harness.prompts, [])
        self.assertTrue(execute.calls)

    def test_harness_decision_routes_to_execute_when_disabled(self) -> None:
        deepseek = FakeChat([ChatResult(content="DeepSeek 已完成。")])
        harness = FakeHarness("不应该调用 harness")
        router = make_router(
            FakeDecision("execute_with_harness"),
            execute=deepseek,
            harness=harness,
            tools=FakeTools(),
            harness_enabled=False,
        )
        result = router.route("跨模块重构整个项目")
        self.assertEqual(result.decision, "execute_with_harness")
        self.assertEqual(result.action, "execute")
        self.assertTrue(result.meta["harness_disabled"])
        self.assertEqual(result.meta["routed_to"], "execute_with_llm")
        self.assertIn("DeepSeek", result.text)
        self.assertEqual(harness.prompts, [])

    def test_execute_does_not_escalate_when_harness_disabled(self) -> None:
        router = Router(
            FakeDecision("execute_with_llm"),
            AlwaysToolChat([]),
            FakeHarness("done"),
            FakeTools(),
            summarize_harness=False,
            max_tool_steps=1,
            escalate_to_harness=True,
            harness_enabled=False,
        )
        with self.assertRaises(ToolLoopExhausted):
            router.route("创建一个多模块项目")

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
