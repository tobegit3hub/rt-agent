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
                             rewrite_text（qwen3.7-flash 非思考）
                                  打印「原文 / 改写」
                                                 │
                                     decision-model（三选一）
                    ┌────────────────────────────┼────────────────────────────┐
               direct_reply              execute_with_llm            execute_with_harness
          本地规则；无规则时等待前台语音   deepseek-flash 非思考         dsh（默认禁用→execute）
                                          对话 + 读写文件/改代码        仅非常复杂的多步任务
                    └────────────────────────────┼────────────────────────────┘
                                     qwen3-tts-flash / say
                                                 │
                         ffplay ◄──────── 24 kHz WAV / PCM ────────► 扬声器
```

明显的本地直答（问候、时间、日期、自我介绍等）会在**改写和决策之前短路**，
完全不调用任何大模型；其余经过改写的请求再进入决策。

## 三种决策

| 决策 | 本项目的执行逻辑 | 例子 |
| --- | --- | --- |
| `direct_reply` | `rt_agent/direct.py` 本地规则直接回答（问候、感谢、自我介绍、时间日期等），**不调用任何大模型**；本地无规则时不调用 LLM/TTS，`direct_wait` 等待前台原始语音输出 | “你好”“介绍一下你自己”“现在几点” |
| `execute_with_llm` | 调 `deepseek-flash`，**非思考模式**，带读写文件/精确编辑/命令/测试工具；普通对话、解释、翻译、写作、分析和代码修改都走这里 | “解释一下什么是幂等”“把这句话翻译成英文”“给 add 函数加参数校验”“列出当前目录” |
| `execute_with_harness` | **真实 dsh 后端默认禁用**，默认改走 `execute_with_llm`；加 `--harness-enabled` 才调用 `dsh --profile headless` | “从零创建多模块项目并补测试”“跨模块重构并迁移框架” |

核心边界：

- **direct_reply**：完全不需要模型和工具的最短回答。明显的本地直答会在改写和决策前直接返回；
  如果决策仍为 `direct_reply` 但没有本地规则，不调用大模型，直接等待前台原始语音。
- **execute_with_llm**：所有需要大模型的普通请求——对话、解释、翻译、写作、总结、分析，
  以及读写文件、运行命令/测试、局部修改代码。DeepSeek Flash 在**同一个持久会话**中完成。
- **execute_with_harness**：只有明确跨文件、跨模块、需要多轮规划—执行—验证—迭代的
  复杂编程任务，或从零创建多模块/CLI/测试的完整项目才选。普通问答、单文件修改、
  加一个函数、改配置、修一个明确 bug，一律不走 harness。

> `chat_with_llm` 已移除；原先的对话问题现在全部路由到 `execute_with_llm`。

> **当前默认关闭真实 harness 后端**：决策仍可以是 `execute_with_harness`，但执行时会落到
> `execute_with_llm`（DeepSeek + 工具），并在结果里标记 `harness_disabled`。
> 需要恢复真实 `dsh` 时加 `--harness-enabled`。

> `direct_reply` 不再回退到 `execute_with_llm`。本地有规则就本地回答；本地无规则时
> 不发 commentary、不合成 TTS，只通过 `internal.direct_wait` 恢复前台原始语音输出。

## 每个语音进程一个 DeepSeek session

- 每次启动 `rt_developer_agent.py`，都会新建一个 `ExecuteSession`（启动日志打印
  `execute session: xxxxxxxxxxxx`）。
- 该进程内所有 `execute_with_llm` 调用都复用同一个 session：消息列表里保留之前的
  用户问题、助手回答、工具调用和工具结果，所以可以自然追问“继续”“再改一下”。
- 同一次运行内多个 execute 任务会被 session 锁串行化，避免并发写乱同一段对话。
- 关闭语音进程后 session 不会持久化；下次启动是全新的 session。

## 关键设计

### 1. 用 Qwen-Audio-Live 的 Client 委派拿“轮次边界”

前台模型按提示词把需要后端处理的请求委派给应用（`delegation.type = client`）；
简单问候/寒暄/自我介绍可以直接用前台自己的声音回答，不经过后端。
应用从 `session.delegation.created` 拿到 `delegation_id` 和任务文本，处理完后回传。

任务文本优先使用 `context.messages` 里**用户自己的 ASR 原话**，而不是前台模型的
`summary`。例如用户说“介绍一下你自己”，前台可能把 summary 改写成“准备一段自我介绍”，
那样会被误判成 `execute_with_llm`。`summary` 只作为后端提示（“前台理解”）传入。

### 2. 先判定是否需要改写，再改写

用户语音转成文字后，不会无条件调用改写模型。先调一次 **decision-model** 的
`noul` 题，得到 `P(需要改写)`；只有概率达到阈值（默认 `0.8`）才调用
`qwen3.7-flash` 按 [`rewrite.py`](../../maas-101/aliyun/rewrite_text/rewrite.py)
的规则改写：

```text
[rewrite-decision] P(需要改写)=0.92，阈值=0.80
[rewrite] 原文: 那个，嗯，就是，我想问一下之前说的那个报告能不能今天下班前给我
[rewrite] 改写: 请提供之前提到的报告，并在今天下班前交付。
```

清晰、简洁的请求不会改写：

```text
[rewrite-decision] P(需要改写)=0.00，阈值=0.80
[rewrite] 低于阈值，使用原文
```

- 改写只做表达整理，保留人称、约束、时间、数量、交付物；不回答问题。
- 改写失败（超时、截断、空输出）会打印警告并回退到原文，不影响后续路由。
- 明显的本地直答（问候、时间、日期、自我介绍等）会在改写和决策前短路，完全不调大模型。
- 用 `--no-rewrite` 可关闭；`--rewrite-threshold` 调整阈值；
  `--rewrite-model` / `--rewrite-max-tokens` 调整改写模型。

### 3. 唯一的执行模型：DeepSeek Flash + 持久 session

`chat_with_llm` 已经移除，普通对话和代码修改都由 **`execute_with_llm`** 承担：

- 模型：`deepseek-flash`，请求体 `thinking={"type":"disabled"}`（非思考模式）。
- 每次语音启动创建一个 `ExecuteSession`，进程内所有 execute 调用复用同一个消息列表；
  之前的用户问题、助手回答、工具调用和工具结果都会保留，支持“继续”“再改一下”这类追问。
- 工具循环默认允许最多 50 步（`--tool-steps` 可调），工具包括：
  - `read_file` / `list_directory`
  - `edit_file` 唯一匹配的最小替换
  - `write_file` 创建新文件或整体重写
  - `run_command` 跑测试/验证
  - `get_current_time`
- 只是对话/解释/翻译时，模型直接回答，不调用工具。
- 用完工具步数且启用了真实 harness 时，才自动升级到 harness。

DeepSeek 的认证读取 `DEEPSEEK_API_KEY`，也可以用 `--deepseek-key-file` 指定文件；
endpoint 默认 `https://api.deepseek.com`，可用 `--deepseek-base-url` 或
`DEEPSEEK_BASE_URL` 覆盖。

### 4. 路由结果用独立 TTS 播报

实测中，Client 模式的 `session.commentary.append` 在**长时间任务**结束后不一定能让
前台模型重新开口（前台轮次已经结束）。为了保证 harness 跑几分钟后结果仍能播出来，
路由结果由 `qwen3-tts-flash`（默认音色 `Cherry`）或 macOS `say` 播报：

- 委派到达后，前台模型的音频被静音（只保留它已经缓冲的短确认）；
- 任务完成后发送 `commentary.append`（给前台补上下文），同时用 TTS 播报结果；
- 用户再次开口时，重新允许前台音频，进入下一轮。

`--tts off` 会退回“让前台模型播报 commentary”的旧行为；短任务通常可以，长任务可能没有声音。

### 5. 持续收音与语音打断

- 麦克风一直以 20 ms 帧上行；`turn_detection.type = duplex`，前台边说边听。
- 收到委派后不会立刻提交：等待 `--input-settle`（默认 1.0s）静默；短停顿继续累积
  ASR 文本，直到用户完整说完。命令行会打印“收到委派（等待完整语音）”和“提交任务”。
- 本地 RMS 检测：前台或 TTS 正在出声时，连续约 80 ms 的用户语音会触发打断，
  立即杀掉播放进程，并丢弃旧回复的后续音频/字幕。
- 打断后，等用户新一轮说话、且没有待执行任务/TTS 播放时，才重新允许前台音频。
- `R+T` 或终端回车：暂停/继续麦克风；`Ctrl+C` 退出。
- 说 **“取消 / 停止 / 别做了 / cancel”**：取消正在跑的 harness（kill 进程组），
  停掉当前 TTS，并播报“已停止当前任务”。

> 外放时 Mac 麦克风会拾取扬声器声音，可能误触发打断或让模型自问自答。
> 建议戴耳机；没有耳机时用 `R+T` 暂停，或加 `--no-barge-in`。

### 6. 前台没委派时的 ASR 兜底

前台模型偶尔会直接回答短问候，或干脆不委派。主循环会累计
`input_transcript.delta`；如果 1.8 秒内既没有委派、前台也没有输出字幕，就把这段
ASR 文本当成一轮任务，走同一套决策路由（`synthetic` 任务，不回传 `commentary`）。
这样“你好”这类短输入也不会没有响应。

### 7. 重复委派合并与幂等

前台模型经常对同一轮发出 2~3 个 `delegation.created`。`TaskManager` 按规范化文本
合并到同一个任务，只执行一次；任务完成后 6 秒内再次收到同一任务，直接重放结果，
不重复跑 LLM/harness。

## 快速开始

```bash
cd rt-developer
python3 -m pip install -r requirements.txt
brew install ffmpeg                 # 需要 ffmpeg 和 ffplay

export ALIYUN_API_KEY=sk-...        # Qwen / live / decision / TTS
export DEEPSEEK_API_KEY=sk-...      # execute_with_llm + harness
export WORKSPACE=/path/to/project   # 必填：所有操作的工作目录

python3 rt_developer_agent.py "$WORKSPACE" --check
python3 rt_developer_agent.py "$WORKSPACE"
```

### 工作目录（必填）

第一个位置参数是工作目录，可以是仓库根目录或任意项目目录：

```bash
python3 rt_developer_agent.py /Users/me/code/my-project
```

启动后程序会：

1. 校验目录存在且是目录；
2. `chdir` 到该目录；
3. 把该目录传给 DeepSeek 的 `read_file` / `write_file` / `edit_file` /
   `run_command` 工具和 harness；
4. 在 execute session 的系统提示里写明“当前工作目录”。

所以后续所有大模型请求产生的文件读写、命令执行和测试都默认以这个目录为基准，
不再使用 rt-developer 自己的目录。`--route`、`--check`、`--replay` 也需要传工作目录。

如果没有设置 `ALIYUN_API_KEY`，程序会依次查找：

1. `--key-file`
2. `./.apikey`
3. `../maas-101/aliyun/.apikey`（本机工作区的便捷回退）
4. `RT_AGENT_KEY_FILE`

### DeepSeek 凭证

`execute_with_llm` 需要 DeepSeek；`execute_with_harness` 默认已改走 `execute_with_llm`，
所以默认只需要 `execute_with_llm` 的 key。若加 `--harness-enabled` 启用真实 harness：

- `execute_with_llm` 直接调 `https://api.deepseek.com/chat/completions`；
- `execute_with_harness` 执行 `dsh --profile headless`，`dsh` 也需要同一把 key。

启动语音进程前在同一个 shell 里：

```bash
export DEEPSEEK_API_KEY=sk-...
# 或者：python3 rt_developer_agent.py "$WORKSPACE" --deepseek-key-file /path/to/key
```

`dsh` **不会**自动继承正在运行的 DSH Web/TUI 进程里的凭证。缺 key 时：

- `execute_with_llm` 会播报“需要 DeepSeek Flash：请 export DEEPSEEK_API_KEY…”；
- harness 会返回 `MISSING_CREDENTIAL: ... no API key for provider route "deepseek-official"`。

## 不连语音的用法

```bash
# 只看决策与执行结果，不连麦克风
export WORKSPACE=/tmp
python3 rt_developer_agent.py "$WORKSPACE" --route "你好"                         # direct_reply
python3 rt_developer_agent.py "$WORKSPACE" --route "把这句话翻译成英文：今天天气不错"  # execute_with_llm
python3 rt_developer_agent.py "$WORKSPACE" --route "列出当前目录的文件"           # execute_with_llm
python3 rt_developer_agent.py "$WORKSPACE" --route "给 add.py 的 add 函数加参数校验"  # 会真的改文件
python3 rt_developer_agent.py "$WORKSPACE" --route "跨模块重构整个项目并补全测试"    # 默认走 DeepSeek
# 需要真实 dsh harness 时：
python3 rt_developer_agent.py "$WORKSPACE" --harness-enabled --route "跨模块重构整个项目并补全测试"
python3 rt_developer_agent.py "$WORKSPACE" --route "取消"

# JSON 输出，便于脚本消费
python3 rt_developer_agent.py "$WORKSPACE" --json --route "解释一下什么是幂等"
```

`--route` 会真实调用 decision-model / DeepSeek / harness（可选），适合验证端到端路由。
`execute_with_llm` 会真的读写文件，先用 `/tmp` 或测试仓库验证。

### 用录音回放联调

```bash
# 生成一段 16 kHz / 16-bit / 单声道 PCM
say -v Tingting -o /tmp/q.aiff "你好，请介绍一下你自己"
ffmpeg -i /tmp/q.aiff -ar 16000 -ac 1 -f s16le /tmp/q.pcm

# 代替麦克风走完整实时会话；--no-playback 只打印
python3 rt_developer_agent.py "$WORKSPACE" --replay /tmp/q.pcm --no-playback --tts off
```

回放模式会持续保持会话，直到任务完成、TTS 播完且静默数秒后自动退出。

## 常用参数

| 参数 | 说明 |
| --- | --- |
| `<workspace>` | **必填**；工作目录，后续所有模型操作都以此目录为基准 |
| `--voice qingyou` | 前台音色（`yunshu` / `xiaoman` / `wanfeng` / `qingyou` / `poxiao` / `maiya` / `wulong` / `xuesong`） |
| `--mic :default` | ffmpeg avfoundation 输入设备 |
| `--barge-in / --no-barge-in` | 是否允许开口打断，默认开 |
| `--barge-threshold 0.12` | 打断所需的麦克风 RMS |
| `--tts qwen / say / off` | 路由结果播报引擎，默认 `qwen` |
| `--tts-voice Cherry` | qwen3-tts-flash 音色 |
| `--no-playback` | 只打印，不播放任何声音 |
| `--no-hotkey` | 不注册全局 R+T，仅保留终端回车 |
| `--decision-model decision-model` | 决策模型名 |
| `--rewrite / --no-rewrite` | 决策前是否用 Qwen 改写语音文本，默认开 |
| `--rewrite-model qwen3.7-flash` | 改写模型 |
| `--rewrite-temperature 0.2` | 改写温度 |
| `--rewrite-max-tokens 256` | 改写输出上限；截断会回退原文 |
| `--rewrite-timeout 30` | 改写请求超时秒数 |
| `--rewrite-threshold 0.8` | `P(需要改写)` 达到此阈值才调用改写模型 |
| `--deepseek-model deepseek-flash` | `execute_with_llm` 使用的 DeepSeek 模型 |
| `--deepseek-key-file PATH` | DeepSeek API Key 文件；默认读 `DEEPSEEK_API_KEY` |
| `--deepseek-base-url URL` | DeepSeek endpoint，默认 `https://api.deepseek.com` |
| `--deepseek-timeout 120` | DeepSeek 请求超时秒数 |
| `--tool-steps 50` | `execute_with_llm` 的最大工具调用步数 |
| `--escalate-to-harness / --no-escalate-to-harness` | 聚焦修改用完工具步数后是否自动升级到 harness，默认开（仅 `--harness-enabled` 时生效） |
| `--enable-thinking / --no-enable-thinking` | 是否启用 DeepSeek 思考；默认关闭 |
| `--harness-enabled / --no-harness-enabled` | 是否启用真实 dsh harness；默认关闭，改走 execute_with_llm |
| `--harness-cmd "dsh --profile headless"` | harness 命令（仅在启用时使用） |
| `--harness-timeout 600` | harness 超时秒数 |
| `--summarize-harness / --no-summarize-harness` | 是否用 LLM 把长结果压成一句播报 |
| `--tools / --no-tools` | `execute_with_llm` 是否启用文件/命令工具（默认开） |
| `--command-tool / --no-command-tool` | 是否允许 DeepSeek 调 `run_command` |
| `--history-turns 6` | 带给后端的对话轮数 |
| `--speech-limit 600` | 播报文本最大字符数（Qwen TTS 上限 600） |
| `--input-settle 1.0` | 收到委派后等待用户继续说话的静默秒数，然后提交完整文本 |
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
├── rt_developer_agent.py   # 入口：工作目录、WebSocket 主循环、麦克风/播放、打断、兜底路由
├── requirements.txt
├── rt_agent/
│   ├── audio.py             # ffmpeg 麦克风、ffplay 播放、RMS、PCM 回放
│   ├── direct.py            # direct_reply 本地规则
│   ├── errors.py
│   ├── hotkey.py            # 全局 R+T
│   ├── protocol.py          # delegation 解析、取消词、Markdown 清洗、harness NDJSON
│   ├── rewrite.py           # 语音文本改写（qwen3.7-flash 非思考）
│   ├── router.py            # 决策 → 执行 → 播报文本；会话历史
│   ├── services.py          # SystemOne 决策、DeepSeek execute/session、harness、本地工具
│   ├── tasks.py             # 任务线程池、进度/结果 outbox、去重、取消
│   ├── tts.py               # qwen3-tts-flash / say 播报与打断
│   └── ui.py                # 终端输出
└── tests/                   # 99 个标准库单元测试
```

## 测试

```bash
cd rt-developer
python3 -m unittest discover -s tests -v
```

覆盖：本地直答规则、delegation 解析与去重 key、取消词、Markdown/代码块清洗、
harness NDJSON、Router 三种路由与工具循环/session 复用/升级、`TaskManager` 合并/幂等/取消/synthetic
任务、本地工具（含 write_file/edit_file）、TTS endpoint 与禁用/打断、
DeepSeek `thinking={"type":"disabled"}`、改写阈值判定、rewrite 输出清洗、`direct_wait`、
同一进程内 execute session 复用。

## 排查

| 现象 | 处理 |
| --- | --- |
| `HTTP 401` | `ALIYUN_API_KEY` 无效，或 key 与 workspace 不属于同一账号 |
| DeepSeek `HTTP 401` | `DEEPSEEK_API_KEY` 无效；`execute_with_llm` 和 harness 都用它 |
| 语音说“需要 DeepSeek Flash” | 启动 shell 没有 `DEEPSEEK_API_KEY`；export 后重启语音进程 |
| 代码修改没生效 | 看终端 `[tool edit_file/write_file]` 结果；`old_text` 必须唯一匹配，先 `read_file` 确认原文 |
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
- `execute_with_llm` 会直接读写当前目录/指定路径的文件，`dsh` 也会执行真实操作；
  语音指令会直接触发文件和命令操作，注意使用范围，重要仓库先备份或先用 `/tmp` 验证。
- Qwen TTS、DeepSeek 与 harness 都会产生额外费用/延迟；长任务播报会等 TTS 合成和播放完成。
- `execute_with_llm` 是为“局部、聚焦”的修改设计的；默认最多允许 50 步工具调用，
  超过后才会报“工具调用超过 50 步”。仍然不够时可以加大 `--tool-steps`，
  或加 `--harness-enabled` 使用真实 dsh。
