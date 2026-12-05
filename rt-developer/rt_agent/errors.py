"""Errors that are safe to show to a human."""

from __future__ import annotations


class AgentError(Exception):
    """A failure whose message can be spoken or printed as-is."""


class TaskCancelled(AgentError):
    """The active task was cancelled by the user or by shutdown."""
