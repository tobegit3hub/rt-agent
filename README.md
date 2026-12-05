# rt-agent

**rt-agent** is a real-time, voice-driven coding agent. Speak naturally, keep
talking while work is in progress, and let a routing layer decide whether a
request needs a quick local answer, a focused code edit, or a full agent loop.

The main implementation lives in [`rt-developer/`](rt-developer/). The original
minimal microphone-and-speaker demo is kept in
[`simple-voice-agent/`](simple-voice-agent/).

## Why rt-agent

- **Continuous, interruptible voice** — full-duplex listening, local barge-in,
  and a spoken “cancel/stop” command. No push-to-talk.
- **Cost-aware routing** — a decision model sends each turn to the cheapest
  path that can finish it:
  - `direct_reply`: local rules, no generative model call; obvious cases also
    skip the decision model;
  - `execute_with_llm`: DeepSeek Flash with file/command/test tools;
  - `execute_with_harness`: the DeepSeek Harness, only for complex new modules,
    large multi-file tasks, or an explicit “use harness” request.
- **One session per voice run** — every `execute_with_llm` turn reuses the same
  DeepSeek conversation, so follow-ups and earlier tool results are preserved.
- **Workspace-scoped** — start with a project directory and all file edits,
  commands, tests, and harness runs happen there.
- **Selective rewriting** — a fast decision model estimates whether the speech
  transcript needs cleanup; only high-confidence cases call the rewrite model.
- **Spoken results and notices** — execution starts with a short voice notice;
  completion speech is queued immediately (short harness results skip the extra
  summary), and answers play through TTS without blocking the mic.

## Architecture

```text
microphone ──ffmpeg──► Qwen-Audio-Live
                           │  ASR + turn delegation
                           ▼
                  rewrite decision (optional rewrite)
                           │
                    decision-model
          ┌────────────────┼─────────────────┐
     direct reply     DeepSeek + tools     Harness
          └────────────────┼─────────────────┘
                    Qwen TTS / say ──► ffplay
```

## Quick start

Requirements: macOS, Python 3.10+, FFmpeg, and the `dsh` CLI for harness runs.

```bash
cd rt-developer
python3 -m pip install -r requirements.txt
brew install ffmpeg

export ALIYUN_API_KEY=sk-...     # Qwen live / decision / TTS
export DEEPSEEK_API_KEY=sk-...   # DeepSeek execute + harness

python3 rt_developer_agent.py /path/to/your/project
```

Useful commands:

```bash
python3 rt_developer_agent.py /path/to/project --check
python3 rt_developer_agent.py /path/to/project --route "explain idempotency"
python3 rt_developer_agent.py /path/to/project --route "use harness to add a CLI module"
```

See [`rt-developer/README.md`](rt-developer/README.md) for the Chinese design
notes, full parameter reference, routing rules, and troubleshooting.
