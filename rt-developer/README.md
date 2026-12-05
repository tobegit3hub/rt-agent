# rt-developer · 持续收音的语音路由 Agent

在 [`simple-voice-agent`](../simple-voice-agent/) 的实时语音链路上，接入
[`execute_with_decision.py`](../../maas-101/aliyun/execute_tool_decision/execute_with_decision.py)
的 `decision-model` 分流逻辑：用户持续说话，前台模型负责听和判断轮次，后端按
`direct_reply` / `execute_with_llm` / `execute_with_harness` 三类执行并播报结果。

```text
麦克风 ──ffmpeg──► 16 kHz PCM ──WebSocket──► Qwen-Audio-Live
                                                 │
                          input_transcript.delta │ session.delegation.created
                                                 ▼
                                     decision-model（三选一）
                       ┌─────────────────────────┼─────────────────────────┐
                   direct_reply             execute_with_llm         execute_with_harness
                   本地规则/时间               qwen3.8-flash + 本地工具      dsh --profile headless
                       └─────────────────────────┼─────────────────────────┘
                                     qwen3-tts-flash / say
                                                 │
                         ffplay ◄──────── 24 kHz WAV / PCM ────────► 扬声器
```

## 三种决策

| 决策 | 本项目的执行逻辑 | 例子 |
| --- | --- | --- |
| `direct_reply` | `rt_agent/direct.py` 本地规则直接给出文本（问候、感谢、自我介绍、时间日期等），不调用 LLM | “你好”“介绍一下你自己”“现在几点” |
| `execute_with_llm` | 调 `qwen3.8-flash`；**默认关闭思考**（`enable_thinking=false`），带一个很小的本地工具循环（列目录、读文件、执行单条命令、取时间），适合“一次 LLM 或单步工具调用” | “把这句话翻译成英文”“列出当前目录的文件” |
| `execute_with_harness` | 调 `dsh --profile headless --json "<任务>"`，流式读取执行进度，结束后用 LLM 压缩成一句可播报的结论 | “修一下这个 bug 并补测试”“在 /tmp 下建一个项目并运行测试” |

决策标准的 `CRITERIA` / `INSTRUCTIONS` 与参考实现保持一致，见
[`rt_agent/services.py`](rt_agent/services.py)。

> `direct_reply` 只用于确实能本地直答的输入；如果决策为 `direct_reply` 但本地规则
> 没命中（例如“解释一下幂等”被低置信度误判），会回退一次 LLM，而不是硬说“好的”。

## 关键设计

### 1. 用 Qwen-Audio-Live 的 Client 委派拿“轮次边界”

前台模型按提示词把**每个请求**委派给应用（`delegation.type = client`）。
应用从 `session.delegation.created` 拿到 `delegation_id` 和任务文本，处理完后回传。

任务文本优先使用 `context.messages` 里**用户自己的 ASR 原话**，而不是前台模型的
`summary`。例如用户说“介绍一下你自己”，前台可能把 summary 改写成“准备一段自我介绍”，
那样会被误判成 `execute_with_llm`。`summary` 只作为后端提示（“前台理解”）传入。

### 2. 路由结果用独立 TTS 播报

实测中，Client 模式的 `session.commentary.append` 在**长时间任务**结束后不一定能让
前台模型重新开口（前台轮次已经结束）。为了保证 harness 跑几分钟后结果仍能播出来，
路由结果由 `qwen3-tts-flash`（默认音色 `Cherry`）或 macOS `say` 播报：

- 委派到达后，前台模型的音频被静音（只保留它已经缓冲的短确认）；
- 任务完成后发送 `commentary.append`（给前台补上下文），同时用 TTS 播报结果；
- 用户再次开口时，重新允许前台音频，进入下一轮。

`--tts off` 会退回“让前台模型播报 commentary”的旧行为；短任务通常可以，长任务可能没有声音。

### 3. 持续收音与语音打断

- 麦克风一直以 20 ms 帧上行；`turn_detection.type = duplex`，前台边说边听。
- 本地 RMS 检测：前台或 TTS 正在出声时，连续约 80 ms 的用户语音会触发打断，
  立即杀掉播放进程，并丢弃旧回复的后续音频/字幕。
- 打断后，等用户新一轮说话、且没有待执行任务/TTS 播放时，才重新允许前台音频。
- `R+T` 或终端回车：暂停/继续麦克风；`Ctrl+C` 退出。
- 说 **“取消 / 停止 / 别做了 / cancel”**：取消正在跑的 harness（kill 进程组），
  停掉当前 TTS，并播报“已停止当前任务”。

> 外放时 Mac 麦克风会拾取扬声器声音，可能误触发打断或让模型自问自答。
> 建议戴耳机；没有耳机时用 `R+T` 暂停，或加 `--no-barge-in`。

### 4. 前台没委派时的 ASR 兜底

前台模型偶尔会直接回答短问候，或干脆不委派。主循环会累计
`input_transcript.delta`；如果 1.8 秒内既没有委派、前台也没有输出字幕，就把这段
ASR 文本当成一轮任务，走同一套决策路由（`synthetic` 任务，不回传 `commentary`）。
这样“你好”这类短输入也不会没有响应。

### 5. 重复委派合并与幂等

前台模型经常对同一轮发出 2~3 个 `delegation.created`。`TaskManager` 按规范化文本
合并到同一个任务，只执行一次；任务完成后 6 秒内再次收到同一任务，直接重放结果，
不重复跑 LLM/harness。

## 快速开始

```bash
cd rt-developer
python3 -m pip install -r requirements.txt
brew install ffmpeg                 # 需要 ffmpeg 和 ffplay

export ALIYUN_API_KEY=sk-...
# 或者：python3 voice_router.py --key-file /path/to/.apikey

python3 voice_router.py --check     # 先自检依赖、key、decision 端点
python3 voice_router.py             # 开始持续语音对话
```

如果没有设置 `ALIYUN_API_KEY`，程序会依次查找：

1. `--key-file`
2. `./.apikey`
3. `../maas-101/aliyun/.apikey`（本机工作区的便捷回退）
4. `RT_AGENT_KEY_FILE`

### harness 的凭证

`execute_with_harness` 实际执行 `dsh --profile headless`。`dsh` 需要自己的模型凭证，
且**不会**自动继承正在运行的 DSH Web/TUI 进程里的凭证。启动语音进程前在同一个 shell 里：

```bash
export DEEPSEEK_API_KEY=sk-...
```

否则 harness 会返回 `MISSING_CREDENTIAL: ... no API key for provider route "deepseek-official"`。

## 不连语音的用法

```bash
# 只看决策与执行结果，不连麦克风
python3 voice_router.py --route "你好"
python3 voice_router.py --route "把这句话翻译成英文：今天天气不错"
python3 voice_router.py --route "列出当前目录的文件"
python3 voice_router.py --route "在 /tmp 下新建 add.py 实现加法，再写测试并运行"
python3 voice_router.py --route "取消"

# JSON 输出，便于脚本消费
python3 voice_router.py --json --route "解释一下什么是幂等"
```

`--route` 会真实调用 decision-model / LLM / harness，适合验证端到端路由。

### 用录音回放联调

```bash
# 生成一段 16 kHz / 16-bit / 单声道 PCM
say -v Tingting -o /tmp/q.aiff "你好，请介绍一下你自己"
ffmpeg -i /tmp/q.aiff -ar 16000 -ac 1 -f s16le /tmp/q.pcm

# 代替麦克风走完整实时会话；--no-playback 只打印
python3 voice_router.py --replay /tmp/q.pcm --no-playback --tts off
```

回放模式会持续保持会话，直到任务完成、TTS 播完且静默数秒后自动退出。

## 常用参数

| 参数 | 说明 |
| --- | --- |
| `--voice qingyou` | 前台音色（`yunshu` / `xiaoman` / `wanfeng` / `qingyou` / `poxiao` / `maiya` / `wulong` / `xuesong`） |
| `--mic :default` | ffmpeg avfoundation 输入设备 |
| `--barge-in / --no-barge-in` | 是否允许开口打断，默认开 |
| `--barge-threshold 0.12` | 打断所需的麦克风 RMS |
| `--tts qwen / say / off` | 路由结果播报引擎，默认 `qwen` |
| `--tts-voice Cherry` | qwen3-tts-flash 音色 |
| `--no-playback` | 只打印，不播放任何声音 |
| `--no-hotkey` | 不注册全局 R+T，仅保留终端回车 |
| `--decision-model decision-model` | 决策模型名 |
| `--chat-model qwen3.8-flash` | LLM 模型名 |
| `--enable-thinking / --no-enable-thinking` | 是否启用 Qwen 思考；默认关闭，降低语音延迟 |
| `--harness-cmd "dsh --profile headless"` | harness 命令 |
| `--harness-cwd /path` | harness 工作目录 |
| `--harness-timeout 600` | harness 超时秒数 |
| `--summarize-harness / --no-summarize-harness` | 是否用 LLM 把长结果压成一句播报 |
| `--tools / --no-tools` | `execute_with_llm` 是否启用本地工具 |
| `--command-tool / --no-command-tool` | 是否允许 LLM 调 `run_command` |
| `--history-turns 6` | 带给后端的对话轮数 |
| `--speech-limit 600` | 播报文本最大字符数（Qwen TTS 上限 600） |
| `--workspace-id llm-xxx` | 改走业务空间专属域名（默认共享入口） |
| `--region cn-beijing` | 业务空间地域 |
| `--url wss://...` | 完全覆盖 live WebSocket 地址（不含 `?model=`） |
| `--base-url https://...` | 覆盖 decision/chat 的 compatible-mode base URL |
| `--tts-url https://...` | 覆盖 TTS endpoint |
| `--replay x.pcm` | 用 PCM 文件代替麦克风 |
| `--check` | 自检后退出 |
| `--route TEXT` | 不连语音，跑一次决策与执行 |
| `--json` | 配合 `--route` 输出 JSON |
| `--verbose` | 打印所有服务端事件和 thinking/commentary 回执 |

## 目录

```text
rt-developer/
├── voice_router.py          # 入口：参数、WebSocket 主循环、麦克风/播放、打断、兜底路由
├── requirements.txt
├── rt_agent/
│   ├── audio.py             # ffmpeg 麦克风、ffplay 播放、RMS、PCM 回放
│   ├── direct.py            # direct_reply 本地规则
│   ├── errors.py
│   ├── hotkey.py            # 全局 R+T
│   ├── protocol.py          # delegation 解析、取消词、Markdown 清洗、harness NDJSON
│   ├── router.py            # 决策 → 执行 → 播报文本；会话历史
│   ├── services.py          # SystemOne 决策、Qwen chat、harness、本地工具
│   ├── tasks.py             # 任务线程池、进度/结果 outbox、去重、取消
│   ├── tts.py               # qwen3-tts-flash / say 播报与打断
│   └── ui.py                # 终端输出
└── tests/                   # 66 个标准库单元测试
```

## 测试

```bash
cd rt-developer
python3 -m unittest discover -s tests -v
```

覆盖：本地直答规则、delegation 解析与去重 key、取消词、Markdown/代码块清洗、
harness NDJSON、Router 三种路由与工具循环、`TaskManager` 合并/幂等/取消/synthetic
任务、本地工具、TTS endpoint 与禁用/打断、chat 请求默认关闭 `enable_thinking`。

## 排查

| 现象 | 处理 |
| --- | --- |
| `HTTP 401` | `ALIYUN_API_KEY` 无效，或 key 与 workspace 不属于同一账号 |
| `HTTP 403 Endpoint.AccessDenied` | 业务空间 ID、地域、key 不匹配；先去掉 `--workspace-id` 走共享入口 |
| 麦克风没有声音 | 系统设置 → 隐私与安全性 → 麦克风，给终端授权；`ffmpeg -f avfoundation -list_devices true -i ""` 查设备 |
| 有字幕没声音 | 检查系统输出；`--no-playback` 对比；TTS 是否 `--tts off` |
| harness 报 `MISSING_CREDENTIAL` | 在启动语音的 shell 里 `export DEEPSEEK_API_KEY=...` |
| harness 没反应/很慢 | 看终端 `[进度]`；`dsh --profile headless --json "..."` 单独试；需要权限的任务加 `--permission-mode`/`--add-dir` 比较麻烦，建议先跑 `--route` 验证 |
| 模型自问自答 | 外放回声。戴耳机，或说完按 R+T 暂停待答；也可 `--no-barge-in` 减少误打断 |
| 短问候没走到决策 | 前台模型可能直接回答了；若它没回答也没委派，1.8 秒后 ASR 兜底会接管 |
| TTS 失败 | 自动回退到 macOS `say`；`--tts say` 可强制本地；`--tts off` 关闭 |
| 想安静测试 | `--no-playback --tts off --replay x.pcm` |

## 已知限制

- 音频 I/O 只针对 macOS（ffmpeg `avfoundation` + `ffplay`/`say`）。
- Qwen-Audio-Live 没有公开的 `response.cancel`；打断是本地停播 + 丢弃后续输出，
  服务端可能仍生成一小段，会计费。
- 路由结果的语音来自 TTS，和前台模型的音色不同；前台只保留很短的确认语。
- 6 秒内完全相同的委派会被当成前台重复事件而忽略（避免委派循环）；想再听一遍请换个说法，或等窗口过去。
- ASR 兜底用 1.8 秒静默判断轮次，用户中途长停顿可能被提前截断。
- `dsh` 会在当前工作目录执行真实操作；语音指令会直接触发文件和命令操作，注意使用范围。
- Qwen TTS 与 harness 都会产生额外费用/延迟；长任务播报会等 TTS 合成和播放完成。
