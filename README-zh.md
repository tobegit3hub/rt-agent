# rt-agent

[English](README.md) | 简体中文

**rt-agent** 是实时全双工语音模型、低延时决策模型与 Harness 编程框架的集大成者。
Real-time agent 带来全新的交互体验：随时语音输入、随时打断，把传统 LM 的
「输入 + 输出」改为只关注最终页面、听取语音播报。

主要实现位于 [`rt-developer/`](rt-developer/)，最早的麦克风 + 扬声器最小示例保留在
[`simple-voice-agent/`](simple-voice-agent/)。

## 演示

一段 30 秒的录屏，展示 rt-agent 通过语音从零完成一个网站页面：

![rt-agent 演示：用语音搭建 Token Plan 页面](videos/rt_agent_develop_website_30s.gif)

上面的 GIF 在 GitHub 上可直接内联播放，为控制体积做了降分辨率处理。
需要原始画质请看
[`rt_agent_develop_website_30s.mp4`](videos/rt_agent_develop_website_30s.mp4)
（H.264/AAC，1.3 MB）或原始文件
[`rt_agent_develop_website_30s.mov`](videos/rt_agent_develop_website_30s.mov)
（3.0 MB）。GitHub 的 Markdown 渲染会剥离 `<video>` 标签，GIF 是 README 里唯一能直接播放的格式。

另有一段约两分钟的完整录屏，展示 rt-agent 通过语音逐轮修改 AI Infra 全站架构页面：
[`rtagent_update_architecture.mp4`](videos/rtagent_update_architecture.mp4)
（H.264/AAC，1080p，12.4 MB）。

## 为什么用 rt-agent

- **连续、可打断的语音** —— 全双工持续收音、本地 barge-in，并支持口头「取消 / 停止」，
  不需要按住说话。
- **成本感知路由** —— 决策模型把每一轮交给能完成任务的最便宜路径：
  - `direct_reply`：本地规则直答，不调用生成式模型；明显直答还会跳过决策模型；
  - `execute_with_llm`：DeepSeek Flash，带文件 / 命令 / 测试工具；
  - `execute_with_harness`：DeepSeek Harness，仅用于复杂新模块、大规模多文件任务，
    或用户明确要求「用 harness」的情况。
- **一次语音会话一个 session** —— 每个 `execute_with_llm` 轮次复用同一段 DeepSeek 对话，
  追问和此前的工具结果都会保留。
- **限定 workspace** —— 启动时指定项目目录，之后的文件修改、命令、测试和 harness 运行都在其中进行。
- **选择性改写** —— 用快速的决策模型判断语音转写是否需要清洗，只有高置信度时才调用改写模型。
- **语音播报结果** —— 执行开始前先播一句简短说明；完成时立即排队播报（较短的 harness 结果
  跳过额外总结），回答通过 TTS 播放且不会阻塞收音。

## 架构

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

## 快速开始

环境要求：macOS、Python 3.10+、FFmpeg，以及用于 harness 运行的 `dsh` CLI。

```bash
cd rt-developer
python3 -m pip install -r requirements.txt
brew install ffmpeg

export ALIYUN_API_KEY=sk-...     # Qwen live / decision / TTS
export DEEPSEEK_API_KEY=sk-...   # DeepSeek execute + harness

python3 rt_agent.py /path/to/your/project
```

常用命令：

```bash
python3 rt_agent.py /path/to/project --check
python3 rt_agent.py /path/to/project --route "解释一下什么是幂等"
python3 rt_agent.py /path/to/project --route "用 harness 创建一个 CLI 模块"
```

中文设计说明、完整参数、路由规则和排查方法见
[`rt-developer/README.md`](rt-developer/README.md)。
