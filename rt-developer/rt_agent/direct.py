"""Local, zero-latency replies for the ``direct_reply`` route.

The decision-model only returns a class, not text.  For small talk we answer
from rules so the voice never waits for an LLM.  Anything without a rule is
reported as a miss; the router then falls back to the LLM rather than speaking
a canned non-answer.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from datetime import datetime

from .protocol import normalize_task

WEEKDAYS = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")

GREETINGS = (
    "你好",
    "您好",
    "你好呀",
    "您好呀",
    "嗨",
    "哈喽",
    "在吗",
    "在不在",
    "早上好",
    "上午好",
    "中午好",
    "下午好",
    "晚上好",
    "hello",
    "hi",
    "hey",
)

GREETING_REPLIES = (
    "你好，我在。",
    "你好，我在听。",
    "在的，有什么可以帮你？",
)

HOW_ARE_YOU = ("你好吗", "您好吗", "你怎么样", "最近怎么样", "最近好吗", "你还好吗")
HOW_ARE_YOU_REPLIES = ("我很好，随时可以帮你。", "挺好的，我在听。")

THANKS = ("谢谢", "谢谢你", "谢谢您", "多谢", "感谢", "辛苦了", "thanks", "thankyou", "thx")
THANK_REPLIES = ("不客气。", "不用谢。", "不客气，随时叫我。")

GOODBYE = ("再见", "拜拜", "晚安", "回头见", "bye", "goodbye", "seeyou")
GOODBYE_REPLIES = ("好的，再见。", "再见，需要时随时叫我。")

ACK = ("好", "好的", "好滴", "行", "可以", "嗯", "嗯嗯", "知道了", "明白了", "懂了", "收到", "ok", "okay", "gotit")
ACK_REPLIES = ("好。", "收到。", "好的。")

APOLOGY = ("对不起", "抱歉", "不好意思", "sorry")
APOLOGY_REPLIES = ("没关系。", "没事。")

IDENTITY = (
    "你是谁",
    "你叫什么",
    "你叫什么名字",
    "介绍一下你自己",
    "介绍下你自己",
    "你能做什么",
    "你会做什么",
    "你会什么",
    "你是什么",
    "你有哪些功能",
    "whoareyou",
    "whatcanyoudo",
)

IDENTITY_REPLY = (
    "我是 RT 语音助手。简单的问候我直接回答；需要知识、翻译或分析时，"
    "我会调用大模型；需要操作本机或修改代码时，我会交给执行代理。"
)

COMPLIMENT = ("你真棒", "你好厉害", "真厉害", "不错", "很好", "goodjob", "awesome")
COMPLIMENT_REPLIES = ("谢谢。", "谢谢夸奖。")

TIME_WORDS = ("现在几点", "几点了", "现在时间", "当前时间", "什么时间", "现在是什么时候")
DATE_WORDS = ("今天几号", "今天日期", "今天是几号", "今天星期几", "今天周几", "今天是什么日子")

POLITE_PREFIX_RE = re.compile(r"^(?:请问|请|麻烦|帮我|帮忙|能不能|可以)+")
TIME_RE = re.compile(
    r"^(?:请问|现在|当前|今天)?(?:是)?(?:几点|几点钟|几点了|什么时间|什么时候|时间)"
    r"(?:了|啊|呢|呀)?$"
)
DATE_RE = re.compile(
    r"^(?:请问|今天|今天是?)?(?:几号|几月几号|日期|星期几|周几|礼拜几|什么日子|什么日期)"
    r"(?:了|啊|呢|呀)?$"
)


def _strip_polite_prefix(text: str) -> str:
    return POLITE_PREFIX_RE.sub("", text, count=1)


@dataclass(frozen=True)
class DirectReply:
    text: str
    rule: str


def _match(normalized: str, phrases) -> bool:
    return normalized in {normalize_task(p) for p in phrases}


def direct_reply(text: str, now: datetime | None = None, rng: random.Random | None = None) -> DirectReply | None:
    """Return a short local reply, or ``None`` when no rule applies."""
    normalized = _strip_polite_prefix(normalize_task(text))
    if not normalized:
        return None
    rng = rng or random

    if TIME_RE.match(normalized) or _match(normalized, TIME_WORDS):
        current = (now or datetime.now().astimezone()).strftime("%H:%M")
        return DirectReply(f"现在是 {current}。", "time")

    if DATE_RE.match(normalized) or _match(normalized, DATE_WORDS):
        current = now or datetime.now().astimezone()
        return DirectReply(
            f"今天是 {current.year} 年 {current.month} 月 {current.day} 日，{WEEKDAYS[current.weekday()]}。",
            "date",
        )

    if _match(normalized, IDENTITY):
        return DirectReply(IDENTITY_REPLY, "identity")

    if _match(normalized, HOW_ARE_YOU):
        return DirectReply(rng.choice(HOW_ARE_YOU_REPLIES), "how_are_you")

    if _match(normalized, GREETINGS):
        return DirectReply(rng.choice(GREETING_REPLIES), "greeting")

    if _match(normalized, THANKS):
        return DirectReply(rng.choice(THANK_REPLIES), "thanks")

    if _match(normalized, GOODBYE):
        return DirectReply(rng.choice(GOODBYE_REPLIES), "goodbye")

    if _match(normalized, ACK):
        return DirectReply(rng.choice(ACK_REPLIES), "ack")

    if _match(normalized, APOLOGY):
        return DirectReply(rng.choice(APOLOGY_REPLIES), "apology")

    if _match(normalized, COMPLIMENT):
        return DirectReply(rng.choice(COMPLIMENT_REPLIES), "compliment")

    return None
