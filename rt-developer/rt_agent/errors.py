"""Errors that are safe to show to a human."""

from __future__ import annotations


class AgentError(Exception):
    """A failure whose message can be spoken or printed as-is."""


class TaskCancelled(AgentError):
    """The active task was cancelled by the user or by shutdown."""


class ToolLoopExhausted(AgentError):
    """A focused execute_with_llm run used up its tool-call budget."""

    def __init__(self, message: str, detail: str = ""):
        super().__init__(message)
        self.detail = detail
