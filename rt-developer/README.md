# rt-developer · 实时语音编程 Agent

`rt-developer` 把连续语音输入接入编码 Agent：前台模型负责听和判断轮次，决策层根据任务复杂度选择本地直答、DeepSeek 代码执行或 DeepSeek Harness，并用语音播报结果。

- 无需按键，持续收音，支持开口打断和语音取消
- 三级路由：本地直答 → DeepSeek + 工具 → Harness
- 每次语音启动一个持久 DeepSeek session，后续任务复用上下文
- 所有文件、命令、测试和 harness 操作默认都在启动时指定的 workspace 中执行
- 按阈值决定是否改写语音文本，避免不必要的模型调用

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

### 环境要求

- macOS
- Python 3.10+
- `ffmpeg` and `ffplay`
- `dsh` CLI（仅真实 harness 需要）

```bash
cd rt-developer
python3 -m pip install -r requirements.txt
brew install ffmpeg
```

### 配置

```bash
export ALIYUN_API_KEY=sk-...     # Qwen live / decision / TTS
export DEEPSEEK_API_KEY=sk-...   # DeepSeek execute + harness
```

- Qwen key 也可用 `--key-file` 指定；未设置时依次查找 `.apikey` 等本地文件。
- DeepSeek key 也可用 `--deepseek-key-file` 指定；`dsh` 使用同一把 key。
- `dsh` 不会继承 DSH Web/TUI 进程的凭证，启动前需在当前 shell 中 export。

### 语音会话

工作目录是必填位置参数，所有模型操作都以它为准：

```bash
export WORKSPACE=/path/to/project
python3 rt_developer_agent.py "$WORKSPACE"
```

启动后可说“取消 / 停止”终止当前任务；`R+T` 或回车暂停/恢复录音，`Ctrl+C` 退出。

### 脚本化调用

不连麦克风，直接验证一次完整路由：

```bash
python3 rt_developer_agent.py "$WORKSPACE" --check

python3 rt_developer_agent.py "$WORKSPACE" --route "你好"
python3 rt_developer_agent.py "$WORKSPACE" --route "解释一下什么是幂等"
python3 rt_developer_agent.py "$WORKSPACE" --route "给 add.py 的 add 函数加参数校验"
python3 rt_developer_agent.py "$WORKSPACE" --route "用 harness 创建一个新模块"
python3 rt_developer_agent.py "$WORKSPACE" --no-harness-enabled --route "跨模块重构整个项目"

python3 rt_developer_agent.py "$WORKSPACE" --json --route "解释一下什么是幂等"
```

`--route` 会真实调用 decision / DeepSeek / harness，并会实际读写 workspace 中的文件。

### 录音回放

用录音代替麦克风做端到端联调：

```bash
say -v Tingting -o /tmp/q.aiff "你好，请介绍一下你自己"
ffmpeg -i /tmp/q.aiff -ar 16000 -ac 1 -f s16le /tmp/q.pcm

python3 rt_developer_agent.py "$WORKSPACE" \
  --replay /tmp/q.pcm --no-playback --tts off
```

### 语音改样式 Demo

一个 3 步的 Token Plan 页面演示：启动后用语音分别调整布局、颜色和字号，页面自动刷新。

```bash
python3 demo/token_plan_demo.py
```

- Step 1 优化布局：卡片等宽对齐、CTA 底部对齐、移动端换行
- Step 2 调整颜色：蓝紫主题、浅灰背景、推荐套餐渐变高亮
- Step 3 调整大小：标题 48px、价格 36px、按钮和间距加大

细节和完整语音指令见 [`demo/README.md`](demo/README.md)。

## 关键设计

| 决策 | 执行逻辑 |
| --- | --- |
| `direct_reply` | 本地规则直接回答，不调用生成式模型；明显直答会跳过改写和决策。无本地规则时不调用 LLM/TTS，`direct_wait` 等待前台原始语音 |
| `execute_with_llm` | `deepseek-flash` 非思考模式，带读写文件、编辑、命令、测试工具；普通对话和代码修改都走这里 |
| `execute_with_harness` | 真实 `dsh --profile headless`，仅用于复杂新模块/多模块创建、复杂编程任务，或用户明确要求 harness；低置信度回落 execute |

- **Voice pipeline**：Qwen-Audio-Live Client delegation 提供 ASR 和轮次边界；收到委派后等待 `--input-settle`（默认 1.0s）静默，短停顿继续合并，完整文本才提交。打断由本地 RMS 检测触发，立即停播并丢弃旧回复。
- **Selective rewrite**：先用 decision-model 估算 `P(需要改写)`，达到 `--rewrite-threshold`（默认 0.8）才调用 `qwen3.7-flash`；命令行打印原文和改写结果，失败时回退原文。
- **Persistent session**：每次语音启动创建一个 `ExecuteSession`，进程内所有 `execute_with_llm` 调用共享同一消息列表，保留此前的用户问题、助手回答、工具调用和工具结果。
- **Tools & safety**：`read_file` / `list_directory` / `edit_file` / `write_file` / `run_command` / `get_current_time`，默认最多 50 步工具调用；`run_command` 和 harness 会真实执行本地操作。
- **Reliability**：确定执行 execute/harness 后，先用 TTS 播放一句“开始处理”的语音说明，再执行任务（`--no-announce` 可关闭）；任务完成时立即停掉前台残留音频并开始结果 TTS，短 harness 结果直接播报，长结果才压缩成一句结论；重复委派按文本合并，6 秒内重复任务直接复用结果；前台未委派且无输出时，1.8 秒后用 ASR 文本兜底。

## 配置项

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `<workspace>` | 必填 | 工作目录；所有文件和命令操作以此为准 |
| `--voice` | `qingyou` | 前台音色 |
| `--barge-in` | on | 允许开口打断 |
| `--tts` | `qwen` | `qwen` / `say` / `off` |
| `--rewrite-threshold` | `0.8` | `P(需要改写)` 达到此值才改写 |
| `--input-settle` | `1.0` | 委派后等待静默的秒数 |
| `--announce` | on | 执行 execute/harness 前播放语音说明 |
| `--deepseek-model` | `deepseek-flash` | execute 模型 |
| `--tool-steps` | `50` | 最大工具调用步数 |
| `--harness-enabled` | on | 使用真实 `dsh`；`--no-harness-enabled` 可关闭 |
| `--harness-min-confidence` | `0.5` | decision 选 harness 的最低置信度 |
| `--no-playback` | off | 只打印，不播放 |
| `--no-hotkey` | off | 禁用全局 R+T |
| `--replay` | — | 用 PCM 文件代替麦克风 |
| `--check` | — | 自检后退出 |
| `--route TEXT` | — | 不连语音，执行一次路由 |
| `--json` | off | `--route` 的 JSON 输出 |
| `--verbose` | off | 打印所有服务端事件 |

完整参数见 `python3 rt_developer_agent.py --help`。

## 测试

```bash
cd rt-developer
python3 -m unittest discover -s tests -v
ruff check .
```

测试覆盖路由、改写阈值、直答等待、session 复用、工具循环、TTS 打断、委派去重和 harness 升级等场景。

## 排查

| 现象 | 处理 |
| --- | --- |
| Qwen `HTTP 401` | 检查 `ALIYUN_API_KEY` 与 workspace 是否匹配 |
| DeepSeek `HTTP 401` | 检查 `DEEPSEEK_API_KEY`；execute 和 harness 共用 |
| 麦克风无输入 | 系统设置 → 隐私与安全性 → 麦克风，给终端授权 |
| 有字幕无声音 | 检查系统输出；先试 `--no-playback` 或 `--tts say` |
| 模型自问自答 | 外放回声；戴耳机或使用 `--no-barge-in` |
| harness 无响应 | 确认 `dsh` 在 PATH、`DEEPSEEK_API_KEY` 已 export，并查看终端 `[进度]` |

## License

Apache License 2.0. See [LICENSE](../LICENSE).
