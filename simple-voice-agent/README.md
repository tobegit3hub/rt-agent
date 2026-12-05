# Qwen-Audio-Live 极简实时语音 Agent

macOS 上的单文件实时语音助手。对着麦克风说话，`qwen-audio-3.1-live`
边听边答；终端实时打印字幕，macOS 扬声器同步播放语音。

- 输入：麦克风 → `ffmpeg` → 16 kHz / 16-bit / 单声道 PCM
- 输出：24 kHz / 16-bit / 单声道 PCM → `ffplay` → 默认扬声器
- 热键 **R+T**：暂停 / 恢复录音（暂停后安心等模型说完，避免扬声器回声）
- 支持打断：暂停后按 R+T 恢复时，若模型还在说会立即停播；加 `--barge-in` 可直接开口打断
- 打断后终端打印 `【响应用户打断】`，这一轮 AI 的后续字幕和语音都不再输出

## 快速开始

```bash
cd simple-voice-agent
python3 -m pip install -r requirements.txt
brew install ffmpeg                 # 需要 ffmpeg 和 ffplay

export ALIYUN_API_KEY=sk-...
python3 voice_agent.py
```

启动后直接说话。终端会显示：

```text
  Qwen-Audio-Live · macOS 实时语音助手
  模型   : qwen-audio-3.1-live（前台 qwen-audio-4.0-realtime-preview）
  操作   : R+T 停止/恢复录音（恢复时若模型正在说，会立即打断）· Ctrl+C 退出
──────────────────────────────────────────────────────────────
✅ 会话已就绪 · voice=qingyou
🎙 录音中，直接说话（按 R+T 暂停）
──────────────────────────────────────────────────────────────
用户 ▸ 你好，请用一句话介绍你自己。
AI   ▸ 我是你的实时语音助手，可以帮你解答问题、查资料，也能陪你聊天。
```

## 推荐用法（外放）

1. 说完一句话，立刻按 **R+T** 停止录音。
2. 模型回答时，麦克风不会把扬声器的声音再喂回去，不会自问自答。
3. 听完再按 **R+T** 恢复录音；如果模型还在说，恢复的同时会立即停播并打断它。

如果戴耳机，可以直接加 `--barge-in`，模型说话时你开口就会停播：

```bash
python3 voice_agent.py --barge-in
```

> 外放时不要一直开着录音等答案。Mac 麦克风会拾取扬声器声音，模型可能把
> 自己的话转写成“用户输入”，形成回声循环。

## 工作原理

```text
麦克风 ──ffmpeg──► 16 kHz PCM ──WebSocket──► qwen-audio-3.1-live
                                                  │
        终端字幕 ◄── input/output_transcript.delta ┤
        ffplay  ◄── output_audio.delta（24 kHz）──┘
```

- 连接地址里的 `model=qwen-audio-3.1-live` 选择服务入口。
- `session.model` 使用 `qwen-audio-4.0-realtime-preview`；按官方文档，
  `duplex` 全双工只支持 preview / flash 前台模型。
- `turn_detection.type = duplex`：模型边说边听，适合低延迟实时对话。
- 会话按秒计费；退出时会发送 `session.close` 并打印本次时长。

### 关于打断

Qwen-Audio-Live 没有公开的 `response.cancel` 事件。因此打断是**本地**的：

- 终端立即打印 `【响应用户打断】`；
- 杀掉 `ffplay`，旧回复已经缓冲的语音一起丢掉；
- 旧回复的后续字幕和语音全部丢弃，不再输出；
- 直到检测到用户的新一轮说话、且 assistant 流安静 0.8 秒后，才恢复输出；
- 服务端可能继续生成完这一轮，这部分仍会计费。

这能保证“你一开口，旧声音立刻停，后续也不再冒出来”，但不会真正取消服务端生成。

## macOS 权限

首次运行前，在 **系统设置 → 隐私与安全性** 中给终端 App 授权：

1. **麦克风**：否则 `ffmpeg` 采不到音频。
2. **辅助功能** 和 **输入监控**：否则 `pynput` 收不到全局 R+T。
   授权后重启终端。

没有热键权限也能用：在终端里按 **回车** 切换录音/暂停。

自检麦克风：

```bash
ffmpeg -f avfoundation -list_devices true -i ""     # 查看设备编号
ffmpeg -f avfoundation -i ":default" -ar 16000 -ac 1 -f s16le -t 2 mic.pcm
```

设备不对时用 `--mic ":1"` 指定编号。

## 常用参数

| 参数 | 说明 |
| --- | --- |
| `--voice qingyou` | 音色：`yunshu` / `xiaoman` / `wanfeng` / `qingyou` / `poxiao` / `maiya` / `wulong` / `xuesong` |
| `--mic ":default"` | ffmpeg avfoundation 输入设备 |
| `--barge-in` | 允许开口打断（建议戴耳机） |
| `--barge-threshold 0.12` | 打断所需的麦克风 RMS 阈值 |
| `--no-playback` | 只打印字幕，不播放（排查用） |
| `--no-hotkey` | 不注册全局热键（排查用） |
| `--workspace-id llm-xxx` | 改走业务空间专属域名（默认走共享入口） |
| `--region cn-beijing` | 业务空间地域 |
| `--url wss://...` | 完全覆盖 WebSocket 地址（不含 `?model=`） |
| `--verbose` | 打印所有服务端事件类型 |

默认连接共享入口 `wss://maas.qianwenaiapi.com/api-ws/v1/live`，只需要
`ALIYUN_API_KEY`。如果账号要求业务空间专属域名：

```bash
python3 voice_agent.py --workspace-id llm-xxxxxxxx
```

## 排查

- **HTTP 401**：`ALIYUN_API_KEY` 无效或没有该模型权限。
- **无法从麦克风采集音频**：检查麦克风权限；用上面的 `ffmpeg` 命令确认设备。
- **R+T 没反应**：补授权“辅助功能/输入监控”；或直接用回车。
- **没有声音**：确认系统输出未静音；先 `--no-playback` 看字幕是否正常。
- **模型自问自答**：外放回声。说完按 R+T 暂停，或戴耳机。
