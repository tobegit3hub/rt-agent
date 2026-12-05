"""Rewrite a spoken request into a clean, explicit prompt.

This is a port of ``maas-101/aliyun/rewrite_text/rewrite.py`` adapted to the
rt-developer service layer.  It keeps the same prompt rules and the same
conservative output cleanup, but uses the existing Qwen ``ChatClient`` with
thinking disabled.  Rewriting happens before the decision-model, and both the
original and the rewritten text are printed for debugging.
"""

from __future__ import annotations

import re

from .errors import AgentError
from .services import ChatClient

DEFAULT_REWRITE_MODEL = "qwen3.7-flash"
DEFAULT_REWRITE_TEMPERATURE = 0.2
DEFAULT_REWRITE_MAX_TOKENS = 256

SYSTEM_PROMPT = (
    "你是 prompt 整理器：把用户的原始输入改写成一段简洁、意图明确、"
    "可以直接作为 prompt 交给大模型的文本。\n"
    "规则：\n"
    "1. 只做表达层面的整理，保持原文的人称和视角（用户说“我”就仍是“我”），"
    "不要把用户的话改写成第三人称的摘要或任务拆解。\n"
    "2. 保留全部意图、关键信息和约束；时间、地点、数量、对象、交付物、截止时间、"
    "格式要求，以及做这件事的目的或背景（给谁用、为什么做）一个都不能删；"
    "也不要新增用户没说过的需求或偏好，不回答输入中的问题。\n"
    "3. 删除的只是语气词、口头禅、重复、寒暄、跑题内容和“请帮我”“作为 AI”"
    "这类客套元话语；明显的指代要补全（“那个东西”“上次说的”要能看出指向）。\n"
    "4. 用户提出的每一项要求都要在输出里对应出现，不能漏项或合并掉；"
    "信息多时输出可以是一小段，不要硬压成一句话。用直接的陈述句或祈使句表达需求，"
    "语句紧凑，但不为了短而丢信息；"
    "疑问句保留疑问语气并以问号结尾，不要改写成“确认 X 是否……”这类祈使句。\n"
    "5. 只输出整理后的 prompt 本身：不要解释、不要前后缀、不要引号、"
    "不要 Markdown 代码块，也不要分点罗列（除非原文本身就是多步骤任务）。\n"
    "示例（只示范风格，不要照抄内容）：\n"
    "输入：那个，我昨天说的那个事儿你还记得吗，就是那个报告，能不能今天下班前给我\n"
    "输出：请提供昨天提到的报告，并在今天下班前交付。\n\n"
    "输入：嗯……我们之前定的那个方案，是不是还得再改一版啊？\n"
    "输出：我们之前定的方案是否还需要再改一版？\n\n"
    "输入：帮我写个脚本，读csv统计每个城市订单数，排个序，空值也处理下\n"
    "输出：写一个脚本，读取 CSV 文件，统计每个城市的订单数，处理空值，并按数量从高到低排序输出。"
)

LABEL_RE = re.compile(
    r"^(?:改写后|改写结果|重写后|整理后|精简后|优化后|润色后|提示词|输出|结果|prompt)\s*[:：]\s*",
    re.IGNORECASE,
)
QUOTE_PAIRS = {('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"), ("「", "」")}


def build_messages(text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"用户输入：\n{text}"},
    ]


def clean_output(raw: str) -> str:
    """Remove a whole code block, a model-added label, paired quotes, extra space."""
    text = (raw or "").strip()
    if not text:
        return ""

    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2:
            text = "\n".join(lines[1:-1]).strip()

    text = LABEL_RE.sub("", text, count=1).strip()

    if len(text) >= 2 and (text[0], text[-1]) in QUOTE_PAIRS:
        text = text[1:-1].strip()

    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


class TextRewriter:
    def __init__(
        self,
        client: ChatClient,
        *,
        temperature: float = DEFAULT_REWRITE_TEMPERATURE,
        max_tokens: int = DEFAULT_REWRITE_MAX_TOKENS,
    ):
        self.client = client
        self.temperature = temperature
        self.max_tokens = max_tokens

    def rewrite(self, text: str) -> str:
        if not (text or "").strip():
            raise AgentError("改写输入为空")
        result = self.client.complete(
            build_messages(text),
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        if result.finish_reason == "length":
            raise AgentError(f"改写输出被 max_tokens={self.max_tokens} 截断")
        cleaned = clean_output(result.content)
        if not cleaned:
            raise AgentError("改写模型返回了空内容")
        return cleaned
