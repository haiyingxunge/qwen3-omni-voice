---
license: apache-2.0
base_model: Qwen/Qwen3-Omni-30B-A3B-Instruct
library_name: llama.cpp
language:
  - zh
  - en
tags:
  - gguf
  - text-to-speech
  - qwen3-omni
  - talker
  - code2wav
  - llama.cpp
---

# Qwen3-Omni Talker + Voice（GGUF，从统一权重里拆出来的）

从 **Qwen3-Omni-30B-A3B-Instruct** 拆出的两个分量 GGUF，让 llama.cpp 能跑 Omni 的原生语音链路
**Thinker → Talker → MTP → Code2Wav**：运行时不需要 Python、不需要 PyTorch、也不需要 transformers。

**Thinker 不在这个仓库里**——用任意一份 Qwen3-Omni-30B-A3B-Instruct 的 GGUF 都行。
这两个文件只负责"说"的那一半。

| 文件 | 大小 | 里面是什么 |
|---|---|---|
| `omni_talker_q8.gguf` | 3.14 GB | Talker 主干，`arch = qwen3omnitalker`，只有 3072 个 codec 码，Q8_0 |
| `omni_voice_q8.gguf` | 0.76 GB | `text_projection`（2048→2048→1024，SiLU）+ MTP / code predictor + Code2Wav + `codec_special_embd` |

SHA256：

```
00c682fa8adf31dd2e4b1a476ae56ab9cb7b746ab0dfb7ef12bb6dee10791e00  omni_talker_q8.gguf
3fc9c5fc45fe4606258a27514746a71d2082651b3ac630a7034d6b960d5cfdc9  omni_voice_q8.gguf
```

## 怎么用

需要一个带 `qwen3omnitalker` arch 和 `llama-omni-tts` 驱动的 llama.cpp 构建：

→ **https://github.com/haiyingxunge/qwen3-omni-voice**（MIT；含补丁、驱动、HTTP 服务和文档）

```bash
llama-omni-tts \
  --thinker /path/to/qwen3-omni-30b-instruct.gguf \
  --talker  omni_talker_q8.gguf \
  --mmproj  omni_voice_q8.gguf \
  -p "你好，我是跑在本地电脑上的千问三全能模型。" --speaker chelsie -o out.wav
```

音色：`chelsie`、`ethan`、`aiden`。一帧 = 80 ms，`--max-frames 600` 约等于 48 秒上限；
停止是靠 codec EOS（id 2150）判的，不是靠长度。

## 里面到底是什么

**Talker** 是"发声的语言模型"，但它从不直接吃文本 token：每一帧的输入都是两路嵌入**相加**——
文本流（thinker 的隐状态经 `text_projection` 投到 1024 维）加 codec 流（上一帧的码嵌入）。
注意力是 Qwen3 那套（显式 `head_dim` 128、q/k 归一化、GQA 16:2、NEOX rope、theta 1e6）；
FFN 是 Qwen2-MoE 那套（128 路由专家取 6、`norm_topk_prob`，外加一个 sigmoid 门控的共享专家）。

**Voice mmproj** 一个文件装了三样：把 thinker 隐状态投到 talker 维度的投影矩阵、每帧把 1 个 cb0 码
扩成 16 个 RVQ 码的 MTP 头、以及把 72 帧窗口声码化成 24 kHz 单声道波形的 Code2Wav。
注意 Omni 的码本是**一张扁平表**（`[n_embd, 16*2048]`，16 行取 **mean**），跟 Qwen3-TTS 的 RVQ 投影不一样。

特殊 codec 码（`codec_special_embd` 的第 0–8 行）：
`nothink 2155 / think_bos 2156 / think_eos 2157 / pad 2148 / bos 2149 / eos 2150 / chelsie 2301 / ethan 2302 / aiden 2303`。

## 这两个文件是怎么来的

从**量化后的 unified GGUF** 里拆出来的，用的是 **[tc-mb/llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni)**
里的 `tools/talker-test/` 两个脚本：

- `extract_talker_from_unified.py`
- `extract_voice_from_unified.py`

只改了脚本顶部的输入/输出路径。**没有重训练、没有微调**，除了重新量化到 Q8_0、重新打包成独立 GGUF，
权重内容本身没被改动。

验证方式：首帧 cb0 序列 `1049, 196, 1914` 与 OmniLlama 在 3090 上记录的轨迹一致；
合成的中文用 faster-whisper 回识别，基本逐字对上。

## 量化和听感

| 分量 | 量化 | 说明 |
|---|---|---|
| Talker | Q8_0 | 约 3.1 GB，和声码器一起能塞进 16 GB 显存 |
| 声码器 / MTP | F16 | 保持无损，本身不大 |
| thinker 词嵌入（喂给 `text_projection` 的那份） | 取决于你的 thinker GGUF | 参考构建是 Q2_K。**没有"换成 Q4/Q5 音色更好"这回事**，见下面的对照实验 |

实测环境 RTX 5060 Ti 16 GB + Ryzen 9 5900X：Talker 冷启动（加载 + 预热）3.8 s，首字 0.24 s，
首音 1.59 s，语速约 4.4 字/秒。

## 对照实验：词嵌入精度与 `top_k`

5 个配置 × 3 段文本 × 每配置 5 次，speaker `chelsie`，`--max-frames 900`：

| 配置 | 中文长句 | 中文短句 | 英文 | 5 次是否同文件 |
|---|---|---|---|---|
| 贪心 + 原生 Q2_K | 9.04 s | 72.00 s | 5.84 s | 是 |
| 贪心 + 重编码 Q4_K | 8.40 s | 72.00 s | 5.68 s | 是 |
| 贪心 + 重编码 Q8_0 | 7.76 s | 72.00 s | 4.96 s | 是 |
| 采样（top-k 0, seed 1234） | 9.52 s | 1.28 s | 5.12 s | 是 |

三点结论：

1. **词嵌入精度不改变"念的字"，只改变"怎么念"**。Q2→Q8 让同一句中文从 9.04 s 缩到 7.76 s（-14%），
   回识别（faster-whisper tiny）文本一字不差，个别字咬字反而更糊。这条链路是离散自回归的，
   微小扰动会把韵律、停顿、语速整体改写，不存在"越清晰越好"的单调关系。
   原始 bf16 词嵌入在本机没有留存，所以"真 Q4/Q5"无法对照，这里用的是把 Q2_K 的行在内存里
   重新量化到 Q4_K/Q8_0 再反量化的模拟（`--embd-quant`）。
2. **`top_k=1` 买到的是确定性，不是稳定性**：同配置同输入跨进程逐字节一致；`top_k=0` 只要种子固定也一样可复现。
3. **短句会不出 codec EOS**：5 字以内的句子容易跑满 900 帧，产出 72 s 文件（只有前 1–2 s 有声）。
   6 个短句上贪心失败 3 个，采样换 4 个种子失败 6/5/3/4 个。参考驱动现在默认开了兜底
   ——每个 72 帧窗口 VOCode 后、以及每次收尾时，都检查末尾 2 s 的 RMS，低于 0.005 就停止并裁掉
   静音尾巴——开兜底后 30 条（6 句 × 5 配置）全部正常，正常采到 EOS 的句子波形逐字节不变。

完整数据、判定口径和复现脚本见代码仓库的 [`docs/tts-benchmark.md`](https://github.com/haiyingxunge/qwen3-omni-voice/blob/master/docs/tts-benchmark.md)。

## 限制

- **短句可能不出 codec EOS**：5 字以内的句子容易跑满帧预算。参考驱动默认开了兜底——每个 72 帧窗口
  VOCode 后、以及每次收尾时，都检查末尾 2 s 的 RMS，低于 0.005 就停止并裁掉静音尾巴
  （`--silence-stop 0` 可关）。这也会顺带消掉句尾三四秒的低电平噪声，前端波形不会拖在语音后面。
- 结果是**确定性的**：同配置同输入逐字节一致，重跑不会变。要绕开坏样本只能改文本、种子或采样方式。
- 按句子合成，超长句靠 72 帧窗口拼接，句间边界没做严格对齐。
- 只接了文本路径，没有视觉/音频输入喂给 talker。
- 断句靠标点，没有句末标点的长文本会攒到 90 字才切。

## 许可与致谢

这两个权重是 **Qwen3-Omni-30B-A3B-Instruct** 的派生形式，原模型由阿里 Qwen 团队以 **Apache-2.0** 发布。
本仓库再分发的是其中一部分经过转换与重量化的权重，随附许可证全文（见 `LICENSE`），
上面也写清了做了什么改动。

- 模型：https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct
- 论文：*Qwen3-Omni Technical Report* —— https://arxiv.org/abs/2509.17765
- 代码 / 论文仓库：https://github.com/QwenLM/Qwen3-Omni

拆分脚本与 talker 张量布局来自 **[tc-mb/llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni)**（MIT），
它本身又是对 **[dgracey01/OmniLlama](https://github.com/dgracey01/OmniLlama)** 参考实现的移植。
Thinker→Talker→MTP→Code2Wav 这套做法是他们的功劳，不是这次上传的。

与阿里 Qwen 团队无隶属关系，也未经其背书。
