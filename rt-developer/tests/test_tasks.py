from __future__ import annotations

import threading
import time
import unittest

from rt_agent.errors import TaskCancelled
from rt_agent.protocol import Delegation
from rt_agent.router import RouteResult
from rt_agent.tasks import Outbox, TaskManager


class QuietPrinter:
    def add(self, role, text):
        pass

    def close_if_idle(self):
        pass

    def newline(self):
        pass

    def log(self, message, prefix="·"):
        pass


class SlowRouter:
    def __init__(self, answer: str = "完成"):
        self.answer = answer
        self.calls: list[str] = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.cancelled = threading.Event()
        self.announce = None

    def route(self, text, cancel_event=None, on_progress=None, hint="", announce=None):
        self.announce = announce
        self.calls.append(text)
        self.started.set()
        if on_progress:
            on_progress("处理中")
        while not self.release.is_set():
            if cancel_event is not None and cancel_event.is_set():
                raise TaskCancelled("cancelled")
            time.sleep(0.01)
        return RouteResult(
            decision="execute_with_llm",
            action="llm",
            text=f"{self.answer}:{text}",
        )

    def cancel_active(self):
        self.cancelled.set()


def delegation(name: str, text: str) -> Delegation:
    return Delegation(
        delegation_id=name,
        text=text,
        summary=text,
        key=text,
        event_id=f"evt_{name}",
    )


def wait_for(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class DirectWaitRouter:
    def __init__(self):
        self.calls: list[str] = []

    def route(self, text, cancel_event=None, on_progress=None, hint="", announce=None):
        self.announce = announce
        self.calls.append(text)
        return RouteResult(
            decision="direct_reply",
            action="direct",
            text="",
            meta={"direct_wait": True},
        )

    def cancel_active(self):
        pass


class TaskManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.router = SlowRouter()
        self.outbox = Outbox()
        self.speak_calls: list[str] = []
        self.manager = TaskManager(
            self.router,
            self.outbox,
            QuietPrinter(),
            max_workers=1,
            idempotency_window=60,
            speak=lambda text, event: self.speak_calls.append(text) or True,
        )

    def tearDown(self) -> None:
        self.router.release.set()
        self.manager.shutdown()

    def drain(self):
        return self.outbox.drain()

    def test_result_is_sent_as_commentary(self) -> None:
        self.manager.submit(delegation("d1", "任务A"))
        self.assertTrue(self.router.started.wait(2))
        self.assertIsNotNone(self.router.announce)
        self.router.release.set()
        self.assertTrue(wait_for(lambda: self.manager.pending_count() == 0))
        events = self.drain()
        commentary = [e for e in events if e["type"] == "session.commentary.append"]
        self.assertEqual(commentary[-1]["delegation_id"], "d1")
        self.assertIn("任务A", commentary[-1]["content"])

    def test_duplicate_delegations_are_coalesced(self) -> None:
        self.manager.submit(delegation("d1", "任务A"))
        self.assertTrue(self.router.started.wait(2))
        self.manager.submit(delegation("d2", "任务A"))
        self.router.release.set()
        self.assertTrue(wait_for(lambda: self.manager.pending_count() == 0))
        self.assertEqual(self.router.calls, ["任务A"])
        events = self.drain()
        commentary = [e for e in events if e["type"] == "session.commentary.append"]
        self.assertEqual(commentary[-1]["delegation_id"], "d2")

    def test_duplicate_after_finish_is_ignored(self) -> None:
        self.manager.submit(delegation("d1", "任务A"))
        self.assertTrue(self.router.started.wait(2))
        self.router.release.set()
        self.assertTrue(wait_for(lambda: self.manager.pending_count() == 0))
        self.drain()
        time.sleep(0.05)
        before = len(self.speak_calls)
        self.manager.submit(delegation("d2", "任务A"))
        time.sleep(0.2)
        self.assertEqual(self.router.calls, ["任务A"])
        self.assertEqual(self.drain_commentary(), [])
        self.assertEqual(len(self.speak_calls), before)

    def drain_commentary(self):
        events = self.drain()
        return [e for e in events if e["type"] == "session.commentary.append"]

    def test_cancel_reports_once(self) -> None:
        self.manager.submit(delegation("d1", "长任务"))
        self.assertTrue(self.router.started.wait(2))
        cancelled = self.manager.cancel_all(delegation("stop", "取消"))
        self.assertEqual(cancelled, 1)
        self.assertTrue(self.router.cancelled.wait(2))
        self.assertTrue(wait_for(lambda: self.manager.pending_count() == 0))
        events = self.drain()
        commentary = [e for e in events if e["type"] == "session.commentary.append"]
        self.assertEqual(len(commentary), 1)
        self.assertEqual(commentary[0]["delegation_id"], "stop")
        self.assertIn("已停止", commentary[0]["content"])

    def test_repeated_cancel_is_debounced(self) -> None:
        self.manager.submit(delegation("c1", "取消"))
        self.manager.submit(delegation("c2", "取消"))
        events = self.drain()
        commentary = [e for e in events if e["type"] == "session.commentary.append"]
        self.assertEqual(len(commentary), 1)

    def test_cancel_with_no_tasks(self) -> None:
        count = self.manager.cancel_all(delegation("stop", "取消"))
        self.assertEqual(count, 0)
        events = self.drain()
        commentary = [e for e in events if e["type"] == "session.commentary.append"]
        self.assertEqual(len(commentary), 1)
        self.assertIn("没有正在执行", commentary[0]["content"])

    def test_synthetic_task_skips_commentary_but_speaks(self) -> None:
        synthetic = Delegation(
            delegation_id="asr_1",
            text="你好",
            summary="",
            key="你好",
            event_id="",
            synthetic=True,
        )
        self.manager.submit(synthetic)
        self.assertTrue(self.router.started.wait(2))
        self.router.release.set()
        self.assertTrue(wait_for(lambda: self.manager.pending_count() == 0))
        events = self.drain()
        self.assertFalse(
            [e for e in events if e["type"] == "session.commentary.append"]
        )
        self.assertTrue(wait_for(lambda: bool(self.speak_calls)))
        self.assertIn("你好", self.speak_calls[-1])

    def test_cancel_synthetic_skips_commentary_and_speaks(self) -> None:
        synthetic = Delegation(
            delegation_id="asr_2",
            text="长任务",
            summary="",
            key="长任务",
            event_id="",
            synthetic=True,
        )
        self.manager.submit(synthetic)
        self.assertTrue(self.router.started.wait(2))
        trigger = Delegation(
            delegation_id="asr_3",
            text="取消",
            summary="",
            key="取消",
            event_id="",
            synthetic=True,
        )
        self.manager.cancel_all(trigger)
        self.assertTrue(wait_for(lambda: self.manager.pending_count() == 0))
        events = self.drain()
        self.assertFalse(
            [e for e in events if e["type"] == "session.commentary.append"]
        )
        self.assertTrue(wait_for(lambda: bool(self.speak_calls)))
        self.assertTrue(any("已停止" in text for text in self.speak_calls))

    def test_direct_wait_skips_commentary_and_speech(self) -> None:
        outbox = Outbox()
        speak_calls: list[str] = []
        manager = TaskManager(
            DirectWaitRouter(),
            outbox,
            QuietPrinter(),
            speak=lambda text, event: speak_calls.append(text) or True,
        )
        manager.submit(delegation("d1", "你好"))
        self.assertTrue(wait_for(lambda: manager.pending_count() == 0))
        events = outbox.drain()
        self.assertTrue(any(e["type"] == "internal.direct_wait" for e in events))
        self.assertFalse(
            [e for e in events if e["type"] == "session.commentary.append"]
        )
        self.assertEqual(speak_calls, [])
        manager.shutdown()

    def test_progress_becomes_thinking_event(self) -> None:
        self.manager.submit(delegation("d1", "任务A"))
        self.assertTrue(self.router.started.wait(2))
        self.assertTrue(wait_for(lambda: self.drain_thinking()))
        self.router.release.set()

    def drain_thinking(self):
        events = self.drain()
        return [e for e in events if e["type"] == "session.thinking.append"]


if __name__ == "__main__":
    unittest.main()
