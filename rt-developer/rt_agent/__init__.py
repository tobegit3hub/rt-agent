"""rt-agent: a continuous, interruptible voice router on Qwen-Audio-Live.

The realtime foreground model owns listening and speaking.  Every substantive
turn is delegated to this package, which uses the decision-model to choose
between a local direct reply, an LLM answer (with a small local tool loop), and
the DeepSeek Harness for multi-step work.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
