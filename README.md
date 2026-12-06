# Qwen3-Omni 本地语音栈（llama.cpp / GGUF）

把 **Qwen3-Omni-30B-A3B** 的原生语音链路 —— **Thinker → Talker → MTP → Code2Wav** —— 跑在纯 C++ 的
`llama.cpp` 上：不装 `transformers`，不装 PyTorch，运行时只需要编译好的一个 exe 加三个 GGUF。

外面再包一层本地 HTTP 服务：**一次 POST（音频 + 文字）→ SSE（文本增量 + 24 kHz PCM）**，
配一个点按式录音、念到哪句哪句亮的前端。

```
浏览器 ──POST /voice-chat──► omni_chat_omni.py :8085 ──► llama-server :8093  (thinker，听音频+出文本)
                                   │                          │
                                   │  ◄── 文本流（逐句切分）──┘
                                   ▼
                          llama-omni-tts --server  ──► 24 kHz PCM（按句回吐）
```

## 这套东西干了什么

| 段 | 权重 | 干什么 |
|---|---|---|
| **Thinker** | `qwen3-omni-30b-instruct.gguf`（8.45 GB）+ `mmproj-qwen3-omni.gguf`（1.23 GB） | 真正的"大脑"：吃音频/图片/文字，吐文字。走 llama.cpp 自己的 server，正常加载 |
| **Talker** | `omni_talker_q8.gguf`（3.14 GB，arch `qwen3omnitalker`） | 文本 → 16 路 RVQ 码。本仓库新增的 arch，`src/models/qwen3omnitalker.cpp` |
| **MTP + Code2Wav** | `omni_voice_q8.gguf`（0.76 GB） | 每帧出 16 个码，攒 72 帧过声码器变成波形。走 mtmd 的 `qwen3tts-gen`，加了扁平码本变体 |

**加载上的关键点**（这也是本仓库存在的理由，细节在 [`docs/architecture.md`](docs/architecture.md)）：

1. Thinker 只用来**拿词表和词嵌入表**：`token_embd.weight` 按行从文件里直接读 + 反量化，不跑前向。
2. Talker 的输入不是普通 token，而是 **thinking 隐状态投影后的 1024 维向量**：`text_projection`
   从 mmproj 里直读（2048→2048→1024 + SiLU），prompt 按 chatml 组装，assistant 段拆成
   `h0 h1 h2 + pad×4 + tts_bos + h3`，同一位置再叠一层 codec 特殊码（nothink / think_bos / think_eos /
   speaker / pad / bos）。
3. 生成是**逐帧 MTP**：每帧 cb0 贪心取一个码 → GEN_CODE 出 16 个码 + 回馈嵌入 → 和"这一帧该有的文本/填充"
   叠加成下一帧输入。cb0 采到 2150（codec EOS）自动停。
4. Code2Wav 用的是 **Omni 的扁平码本**（一张 `[n_embd, n_codebooks*codebook_size]` 表，16 行取 **mean**），
   不是原 Qwen3-TTS 的 RVQ 投影，所以给 `qwen3tts-gen.cpp` 加了 `quant_decode_flat`。

## 模型

全部是 GGUF，运行时只读文件，不需要原始 15 个 safetensors 分片。

**拆分好的 Talker 与 Voice 已经传到 Hugging Face：**
[`hai15665/qwen3-omni-talker-voice-gguf`](https://huggingface.co/hai15665/qwen3-omni-talker-voice-gguf)
（Apache-2.0 派生权重，含中文模型卡与 SHA256）。thinker 请自行准备，下面表里只有它的文件名。

| 文件 | 大小 | 说明 |
|---|---|---|
| `qwen3-omni-30b-instruct.gguf` | 8.45 GB | thinker，Q4 左右；`--model` 用 `qwen3-omni-30b-instruct` |
| `mmproj-qwen3-omni.gguf` | 1.23 GB | thinker 的视觉/音频前端 |
| `omni_talker_q8.gguf` | 3.14 GB | Talker，Q8_0 |
| `omni_voice_q8.gguf` | 0.76 GB | MTP + Code2Wav + text_projection + codec_special_embd |

后两个是从 unified 权重里抠出来的，抠取脚本在 [`llama/tools/gguf/`](llama/tools/gguf)
（`extract_talker_from_unified.py` / `extract_voice_from_unified.py`，改脚本顶部的输入输出路径即可）。

> 模型的许可跟着 Qwen 走（Apache-2.0）。本仓库**不包含任何权重**，只包含代码。

## 构建

需要一个带 `mtmd` 的 llama.cpp（本仓库的补丁基于 ggml-org 主线的 `tools/mtmd` 结构）：

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git apply /path/to/qwen3-omni-voice/llama/patches/0001-omni-tts-support.patch

# 补丁只改已有文件；这两个目录是新增的，直接拷进去
cp /path/to/qwen3-omni-voice/llama/src/models/qwen3omnitalker.cpp   src/models/
cp -r /path/to/qwen3-omni-voice/llama/tools/omni-tts               tools/
cp -r /path/to/qwen3-omni-voice/llama/tools/omni-voice-test        tools/

cmake -B build -DGGML_CUDA=ON           # 或者 -DGGML_VULKAN=ON
cmake --build build -j 24 --target llama-omni-tts
```

补丁内容一览：`llama-arch.{h,cpp}` 注册 `qwen3omnitalker`、`llama-model.cpp` 加映射、
`models.h` 声明类、`tools/CMakeLists.txt` 挂两个子目录、`mtmd` 侧加 `quant_decode_flat` 与几处 hook。
总共约 113 行新增，没有改任何已有行为。

## 跑起来

**一条命令出声**（离线整句）：

```powershell
llama-omni-tts.exe `
  --thinker D:\models\qwen3-omni-30b-instruct.gguf `
  --talker  D:\models\omni_talker_q8.gguf `
  --mmproj  D:\models\omni_voice_q8.gguf `
  -p "你好，我是跑在本地电脑上的千问三全能模型。" --speaker chelsie -o out.wav
```

（可选开关：`--top-k 1` 贪心 / `0` 放开采样，`--seed 1234` 固定随机性，
`--embd-quant Q4_K` 把 thinker 的词嵌入在内存里重编码——只用于对照实验，
`--silence-stop 0` 关掉"窗口末尾静音就收尾"的兜底。细节看 [`docs/tts-benchmark.md`](docs/tts-benchmark.md)。）

**常驻 + HTTP**（两个 Python 服务，零依赖，只要标准库）：

```powershell
$env:OMNI_TALKER_EXE    = 'D:\llama.cpp\build\bin\llama-omni-tts.exe'
$env:OMNI_THINKER_GGUF  = 'D:\models\qwen3-omni-30b-instruct.gguf'
$env:OMNI_TALKER_GGUF   = 'D:\models\omni_talker_q8.gguf'
$env:OMNI_VOICE_GGUF    = 'D:\models\omni_voice_q8.gguf'

# 先有一个 thinker（llama-server，8093，模型名必须是 qwen3-omni-30b-instruct）
# 再起语音对话服务
pwsh scripts/serve.ps1 start          # 8085 语音对话 + 8090 独立 TTS 网关
pwsh scripts/serve.ps1 status
pwsh scripts/serve.ps1 stop
```

`server/omni_tts_omni.py` 自己管 `llama-omni-tts.exe --server` 这个常驻子进程（stdin 一行 TSV 进、
stdout 一行 `OK<TAB>ms<TAB>samples` 出），所以只需要起 Python。

**显存回收**（默认开，2 s 一轮探测）：

- **空闲卸载**：按"最后一次活动"计时（不是固定倒计时），默认 300 s 没请求就把 talker 进程停掉、
  显存还回去；下一次请求自动冷启动，代价约 3–4 s。`OMNI_TTS_IDLE_SEC` 改秒数，`0` 关闭。
- **换模型立刻卸载**：轮询 thinker（默认 `127.0.0.1:8093`）的 `/v1/models`，只看 `status.value == "loaded"`
  的那条——一旦加载的不是 `qwen3-omni-30b-instruct`（按 `--model` 路径或模型 id 认），连续两次确认后
  立刻停 talker 给新模型让显存。`OMNI_EVICT_ON_SWITCH=0` 关闭，`OMNI_THINKER_URL` / `OMNI_THINKER_MODEL` 改探测目标。
- thinker 侧连续 10 分钟没有任何模型加载（router 自己卸了），也把 talker 撤掉。
- 整轮对话期间（`/voice-chat` 从接收到 `[DONE]`）标忙，两个卸载都不会插进来。

## 接口

`POST /voice-chat`，一次请求，服务端内部完成"听 + 想 + 说"：

```json
{"text": "可选，和音频一起发", "audio_b64": "<16k wav>", "voice": "chelsie", "max_frames": 900}
```

回 SSE，四种事件：

| 事件 | 内容 | 用途 |
|---|---|---|
| `{"t":"…"}` | 文本增量 | 边想边画，不等整段 |
| `{"s":{"i":0,"t":"整句"}}` | 第 i 句定稿 | 前端做成可高亮的 span |
| `{"a":"<b64>","i":0}` | 第 i 句的 PCM（24 kHz / s16le / 单声道） | 接龙播放 + 按 i 高亮 |
| `{"m":{...}}` | 统计（字数、块数、合成耗时、跳过数） | 收尾 |

`GET /health` → `{"ok":true,"talker":true,"model":"qwen3-omni-30b-instruct"}`。

页面那头（[`web/voice-chat.js`](web/voice-chat.js)）值得抄的两点：

- **点按式录音**：点一下开始、再点一下结束。长按会调出手机系统菜单并 `pointercancel` 掉录音。
- **朗读跟随**：文本先到、音频后到，靠句号 `i` 对齐，音频真正起播那一刻才给那一句加底色
  （不是逐字同步，也不是等音频）。
- 送合成前会剥掉 `*旁白*`、`（轻声）` 这类舞台说明——模型很爱写，原样念出来又慢又怪。

## 端口

| 端口 | 谁 | 对外 |
|---|---|---|
| 8093 | `llama-server`（thinker） | 本机 |
| 8085 | `omni_chat_omni.py`（语音对话） | 本机，由网页反代 |
| 8090 | `omni_tts_omni.py`（OpenAI 兼容 TTS 网关，可选） | 本机 |

故意避开常见的 8080（很多机器上已经有别的 TTS 占着）。全部可用环境变量 / `--port` 改。

## 实测

RTX 5060 Ti 16 GB + Ryzen 9 5900X，`-ngl 99`：

| 项 | 数值 |
|---|---|
| Talker 冷启动（加载 + 预热） | 3.8 s |
| 首字（thinker 出第一个字） | 0.24 s |
| 首音（第一块 PCM 到页面） | 1.59 s |
| 21 字一句 | 音频 4.08 s |
| 语速 | 约 4.4 字/秒 |
| 13 字（剥旁白前后） | 7.6 s → 2.96 s |

回识别（faster-whisper tiny）基本逐字对上；音质受 Q8_0 talker + Q2_K 词嵌入 + F16 声码器的混合量化影响。

关于"贪心是不是更稳""换 Q4/Q5 词嵌入音色会不会更好"，做过一轮对照实验（5 配置 × 3 文本 × 5 次，
外加 6 短句 × 5 配置），结论和数字都在 [`docs/tts-benchmark.md`](docs/tts-benchmark.md)：

- 同配置同输入**逐字节可复现**，包括 `top_k=0`（随机性来自种子，不是 top-k）。
- 换词嵌入精度只是**改写整条码流轨迹**：中文长句 Q2→Q8 时长 9.04 s → 7.76 s，回识别文本一字不差。
- 5 字以内的短句经常**不出 codec EOS**，跑满 900 帧产出 72 s 文件（只有前 1–2 s 有声）；贪心 3/6 中招，
  采样更差（平均 4.5/6）。

## 已知限制

- **短句可能不出 codec EOS**：5 字以内的句子容易跑满帧预算。驱动默认开了兜底——每个 72 帧窗口
  VOCode 后检查末尾 2 s 的 RMS，低于 0.005 就收尾并裁掉静音尾巴（`--silence-stop 0` 可关）。
  开兜底后 6 短句 × 5 配置 30 条全部正常；正常采到 EOS 的句子波形逐字节不变。
- 结果是**确定性**的：同配置同输入逐字节一致，重跑不会变。要绕开坏样本只能改文本、`--seed` 或采样方式。
- 一次算完一整段，超长文本按 72 帧窗口拼接，句间边界没做严格对齐。
- 只接了 thinker 的文本路径（词嵌入 + text_projection），没接视觉/音频进 talker。
- 中文标点以外的语言断句靠标点，长句没有标点会攒到 90 字才切。

## 来源与引用

这套代码不是从零发明的，站在四个项目的肩膀上。**前两个是直接对应的参考实现**：

1. **[tc-mb/llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni)** —— llama.cpp 的 Omni 分支，
   最早把 Talker 搬进 llama.cpp 的地方。本仓库的权重抠取脚本
   （`extract_talker_from_unified.py` / `extract_voice_from_unified.py`）和 talker 张量布局的核对，
   都来自这里的 `tools/talker-test/`。MIT。
2. **[dgracey01/OmniLlama](https://github.com/dgracey01/OmniLlama)** —— 把 Thinker → Talker → MTP →
   Code2Wav 全链路在 llama.cpp 里跑通的参考实现，附了完整的 chatml/prompt 校准记录、code2wav 变体说明
   和论文清单。本仓库 `qwen3omnitalker` 的 prompt 组装、`quant_decode_flat` 的语义（16 行取 mean）
   都是拿它对照出来的。MIT。
3. **[QwenLM/Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni)** 与
   **[Qwen3-Omni 技术报告](https://arxiv.org/abs/2509.17765)**（Alibaba Qwen 团队）——
   模型本体、chatml 模板、codec 特殊码全部以它为准。权重 Apache-2.0。
4. **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)** —— 底座。本仓库的补丁以它为基线，
   补丁本身也按 MIT 发布。

各自的许可证与原文见 [`NOTICE.md`](NOTICE.md)。

## 许可

本仓库自己的代码（`omni-tts.cpp`、`qwen3omnitalker.cpp`、Python 服务、前端）用 **MIT**。
从上面项目借来的片段保留其原始版权与许可，详见 `NOTICE.md`。模型权重不在本仓库内。
