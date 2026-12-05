# rt-agent

English | [简体中文](README-zh.md)

**rt-agent** combines a real-time full-duplex voice model, a low-latency decision
model, and the Harness coding framework. The real-time agent experience is a
genuinely new one: speak whenever you like, interrupt whenever you like — instead
of the classic LM "input + output" loop, you watch the page it builds and listen
to the spoken summary.

The main implementation lives in [`rt-developer/`](rt-developer/). The original
minimal microphone-and-speaker demo is kept in
[`simple-voice-agent/`](simple-voice-agent/).

## Demo

A 30-second screen recording of rt-agent driving a website build end to end:

<video src="videos/rt_agent_develop_website_30s.mov" controls width="720"></video>

Direct link: [`videos/rt_agent_develop_website_30s.mov`](videos/rt_agent_develop_website_30s.mov)
(H.264/AAC, 30 s, 3.0 MB). Note that GitHub's Markdown renderer strips `<video>`
tags, so use the link or the file directly to play it locally.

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
