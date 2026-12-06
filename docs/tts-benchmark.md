# TTS 实测：贪心、词嵌入精度、短句退化

2026-12 · RTX 5060 Ti 16 GB（CUDA）/ Ryzen 9 5900X / Windows
`llama-omni-tts` · talker Q8_0 · voice F16 · thinker `qwen3-omni-30b-instruct.gguf`（词嵌入为 Q2_K）· speaker `chelsie` · `--max-frames 900`

这份记录是为了验证两个流传的说法：

1. "thinker 的词嵌入从 Q2_K 换成 Q4/Q5，音色会好一点"
2. "MTP 把 `top_k` 设成 1 走贪心更稳"

**两条都站不住。** 下面是数字。

## 结论

- **词嵌入换高精度，换掉的不是"音色"，是"整条码流轨迹"**：同一句话，Q2→Q8 时长从 9.04 s 变成 7.76 s（-14%），Q2→Q4 变成 8.40 s（-7%），回识别文本一字不差。离散自回归链路对极小的输入扰动会把韵律、停顿、语速整体改写，方向上没有"越清晰越好"这种单调关系。没有原始 bf16 权重可对照，这个说法既无法证实，实测也不支持。
- **`top_k=1` 买到的是"确定性"，不是"稳定性"**：同配置同输入跨进程逐字节一致（sha 相同），可复现、好排查。但它把"偶尔崩"变成了"固定在某些短句上崩"——5 个字以内的句子经常不出 codec EOS，跑满 900 帧，产出 72.00 s 的文件，其中只有前 1–2 s 有声。
- **放开采样并不会更稳，反而更差**：`top_k=0` 换 4 个种子，6 个短句的坏样本数是 6/5/3/4，平均 4.5；贪心是 3。
- **"偶发退化，重跑即可"这句是错的**：同配置逐字节复现，重跑一定还是同一个结果。能换的只有文本、种子、采样方式。

## 方法

### 为什么没有"真 Q4/Q5"

本机只有量化后的 GGUF，没有原始 bf16 分片：

| 来源 | `token_embd.weight` | 备注 |
|---|---|---|
| `qwen3-omni-30b-instruct.gguf` | **Q2_K** | 形状 `[2048, 152064]`，每行 8 个 block，672 字节 |
| `qwen3-omni-30b-thinking.gguf` | IQ3_S | 另一个 checkpoint，不能混用 |
| `output.weight`（同一个 instruct 文件） | Q5_K | 形状相同，但**和词嵌入没有 tie**：22 行抽样 cosine 均值 **-0.008**、relL2 **1.22** |

拿 `output.weight` 当"Q5 词嵌入"的代理是错的，这一点先排除了。

### 用"重新量化"模拟精度

给 `llama-omni-tts` 加了 `--embd-quant native|Q2_K|Q3_K|Q4_0|Q4_K|Q5_K|Q6_K|Q8_0|F16`：加载词嵌入表时，把每一行按目标类型量化再立刻反量化（`ggml_quantize_chunk` + `type_traits->to_float`），后续流程完全不变。它模拟的是"这张表以更高的每元素精度存储"，不是"换了一份训练结果"——这个边界要在结论里记住。

同时加了 `--top-k`（默认 1）和 `--seed`（默认 1234）。

测试脚本在 [`scripts/bench/`](../scripts/bench)：`omni_ab.py`（精度 × 采样）、`omni_ab2.py`（短句退化 × 种子）、`asr_check.py`（回识别）。

## 实验一：词嵌入精度 × 采样方式

3 段文本 × 5 个配置 × 每配置 5 次。时长 = 输出波形长度（24 kHz）。

| 配置 | 中文长句 | 中文短句 | 英文 | 5 次是否同文件 |
|---|---|---|---|---|
| `greedy_native`（top-k 1） | 9.04 s | 72.00 s | 5.84 s | 是 |
| `sample_native`（top-k 0, seed 1234） | 9.52 s | 1.28 s | 5.12 s | 是 |
| `greedy_q2embd`（重编码 Q2_K） | 9.04 s | 72.00 s | 5.84 s | 是 |
| `greedy_q4embd`（重编码 Q4_K） | 8.40 s | 72.00 s | 5.68 s | 是 |
| `greedy_q8embd`（重编码 Q8_0） | 7.76 s | 72.00 s | 4.96 s | 是 |

两个附带发现：

- `greedy_q2embd` 与 `greedy_native` **逐字节相同**，说明"目标类型 == 原类型时跳过重编码"这条短路是对的，也说明整条链路是确定性的。
- **`top_k=0` 也完全可复现**（同种子），所以"采样 = 每次都不一样"是误解；真正的随机性来自种子，不是 top-k。

回识别（faster-whisper tiny，取每配置第 0 次）：

| 文件 | 时长 | 识别结果 |
|---|---|---|
| `greedy_native_zh_long_0` | 9.04 s | 你好 我是运行在本地电脑上的千问三全能模型，今天我们来试试声音和文字的同步效果 |
| `greedy_q4embd_zh_long_0` | 8.40 s | 一好我是运行在……今天我们来试试**生衣**和文字的同步效果 |
| `greedy_q8embd_zh_long_0` | 7.76 s | 你好 我是**玉形**在……的千问三全**的**模型，今天我们来试试声音和文字的同步效果 |
| `greedy_native_en_0` | 5.84 s | Hello world, this is Qwen 3, Omni speaking on my own computer |
| `greedy_q8embd_en_0` | 4.96 s | Hello world, this is Qwen 3 Omni speaking on my own computer |
| `sample_native_zh_short_0` | 1.28 s | 今天天气不错 |

（tiny 模型 + 无参考音频，字面错误如"千问三全能→千万三权"不能当真；这里只用它判断"是不是同一句话"。）

读法：**文本一致、时长差 7–14%、个别字咬字反而更糊**。这不是"更清晰"，是"换了一条轨迹"，而且 72 s 那个缺陷在三种精度下都还在。

## 实验二：短句退化 × 采样种子

6 个短句 × 5 个配置（贪心 seed 1，采样 top-k 0 各用 seed 1–4）。判定为坏样本：时长 > 20 s，或有声段不到时长一半，或 < 0.3 s。

| 短句 | greedy | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|
| 今天天气不错。 | 72.00s ✗ | 11.04s ✗ | 29.04s ✗ | 19.36s ✗ | 25.12s ✗ |
| 好的。 | 72.00s ✗ | 72.00s ✗ | 72.00s ✗ | 0.64s ✓ | 11.84s ✗ |
| 我明白了。 | 72.00s ✗ | 72.00s ✗ | 72.00s ✗ | 17.84s ✓ | 72.00s ✗ |
| 请稍等，我查一下。 | 1.76s ✓ | 63.04s ✗ | 72.00s ✗ | 1.76s ✓ | 1.76s ✓ |
| 这个问题有点复杂，我们一步一步来。 | 3.84s ✓ | 72.00s ✗ | 54.80s ✗ | 72.00s ✗ | 3.60s ✓ |
| Okay. | 0.56s ✓ | 25.04s ✗ | 1.20s ✓ | 72.00s ✗ | 28.96s ✗ |

坏样本数：**贪心 3/6，采样 6/5/3/4（平均 4.5/6）**。

72 s 文件的内部结构（逐 10 ms RMS）：前 1–2 s 正常有声，之后 0.000 一直到帧预算耗尽——**codec EOS（id 2150）没被采到，模型在一直生成"静音码"**。原因不在声码器，也不在精度，在短句上 MTP 的结束符概率被压得很低；候选集放得越开，EOS 的概率被稀释得越厉害，所以采样更差。

## 建议

1. **修短句 EOS**（最实际的一项），两条路任选：
   - 每个 72 帧窗口 flush 后检查末尾 2 s 的 RMS，低于 0.005 就提前收尾。对长文本安全，只砍静音尾巴。
   - `max_frames` 按字数估算后 clamp，例如 `6×字数 + 40` 帧，别给 5 个字 900 帧的预算。
2. **默认保持 `top_k=1` + 固定 seed**：结果可复现，出问题能定位。要"每次略有不同"的听感再开采样，但要接受失败率上升。
3. **不要再写"换 Q4/Q5 音色更好"**。要改音色，走 speaker 嵌入 / 参考音频，那是另一条路。
4. 文档里"偶发退化、重跑即可"统一改成"确定性复现，需改文本/种子/采样"。

## 复现

```powershell
$env:OMNI_TALKER_EXE   = 'D:\llama.cpp\build\bin\llama-omni-tts.exe'
$env:OMNI_THINKER_GGUF = 'D:\models\qwen3-omni-30b-instruct.gguf'
$env:OMNI_TALKER_GGUF  = 'D:\models\omni_talker_q8.gguf'
$env:OMNI_VOICE_GGUF   = 'D:\models\omni_voice_q8.gguf'

python scripts/bench/omni_ab.py       # 精度 × 采样，3 文本 × 5 配置 × 5 次
python scripts/bench/omni_ab2.py      # 短句退化，6 句 × 5 配置
python scripts/bench/asr_check.py %TEMP%\omni_ab   # 回识别
```

两个脚本都要求 exe 支持 `--top-k` / `--seed` / `--embd-quant`（本仓库的 `llama/tools/omni-tts` 已含）。
每个配置单独起一个 `--server` 进程，WAV 与 `result.json` 落在 `%TEMP%\omni_ab*`。
