# 端口与部署

## 端口

| 端口 | 进程 | 绑定 | 说明 |
|---|---|---|---|
| 8093 | `llama-server`（router / 单模型） | 建议 127.0.0.1 | thinker。模型名要能对上 `qwen3-omni-30b-instruct`，否则 8085 找不到 |
| 8085 | `server/omni_chat_omni.py` | 127.0.0.1 | 语音对话：`POST /voice-chat` → SSE |
| 8090 | `server/omni_tts_omni.py` | 127.0.0.1 | 可选。OpenAI 兼容 `/v1/audio/speech`，给"只朗读"的场景 |

**为什么不是 8080**：8080 在很多机器上已经被别的 TTS（例如 qwen-tts）占着，且那套服务往往开机常驻。
这条链路默认全部避开，需要改就改：

```powershell
$env:OMNI_TTS_PORT = '8091'
python server\omni_tts_omni.py --port 8091
python server\omni_chat_omni.py --port 8086
```

## 环境变量

| 变量 | 默认 | 作用 |
|---|---|---|
| `OMNI_TALKER_EXE` | 无（必须给） | `llama-omni-tts.exe` 路径 |
| `OMNI_THINKER_GGUF` | 无 | thinker 的 GGUF（只读词表与词嵌入） |
| `OMNI_TALKER_GGUF` | 无 | `omni_talker_q8.gguf` |
| `OMNI_VOICE_GGUF` | 无 | `omni_voice_q8.gguf` |
| `OMNI_THINKER` | `127.0.0.1:8093` | thinker 的地址（host:port，不带协议） |
| `OMNI_THINKER_MODEL` | `qwen3-omni-30b-instruct` | 请求里用的 model 名 |
| `OMNI_TTS_PORT` / `OMNI_TTS_HOST` | 8090 / 0.0.0.0 | 独立 TTS 网关 |
| `OMNI_SPEAKER` | `chelsie` | 默认音色：`chelsie` / `ethan` / `aiden` |

## 起 thinker

任选一种，关键是 `--alias` 要等于 `OMNI_THINKER_MODEL`：

```bash
llama-server -m qwen3-omni-30b-instruct.gguf \
  --mmproj mmproj-qwen3-omni.gguf \
  --alias qwen3-omni-30b-instruct \
  --host 127.0.0.1 --port 8093 -ngl 99 -c 32768
```

（用 `llama-swap` 之类的 router 也行，本机就是 `models.ini` 里一段配 `qwen3-omni-30b-instruct`。）

## 常驻

`scripts/serve.ps1` 用 WMI 起进程并传 `ShowWindow=0`，桌面上不会多出黑框：

```powershell
pwsh scripts\serve.ps1 start
pwsh scripts\serve.ps1 status
pwsh scripts\serve.ps1 stop
```

日志在 `%TEMP%\qwen3-omni-voice\*.log`。

## 反向代理 / 页面

页面和 8085 不同源时，需要把 `/voice-chat` 转过去，并关掉响应缓冲（SSE）：

```nginx
location /voice-chat {
    proxy_pass         http://127.0.0.1:8085;
    proxy_buffering    off;
    proxy_read_timeout 600s;
    proxy_set_header   Connection "";
}
```

服务本身已经发了 `Cache-Control: no-store`、`X-Accel-Buffering: no` 和 CORS 头，直连也能用。
