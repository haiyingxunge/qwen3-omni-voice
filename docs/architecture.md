# 加载与推理：三段权重怎么拼起来

> 这份文档对应 `llama-omni-tts` 的内部实现。想看结论看 [README](../README.md)，这里讲"为什么这么读"。

## 一、三角色，三条不同的加载路径

```
qwen3-omni-30b-instruct.gguf   arch qwen3vlmoe     ──► 只取 tokenizer + token_embd（按行读，不建图）
mmproj-qwen3-omni.gguf                         ──► 视觉/音频前端，给 thinker 用（本工具不用）

omni_talker_q8.gguf            arch qwen3omnitalker ──► llama_model 正常加载（本仓库新增的 arch）
omni_voice_q8.gguf             mtmd mmproj        ──► text_projection + MTP(code predictor) + code2wav
```

### 1. Thinker：只当词表用

`llama-omni-tts` 不跑 thinker 的前向。它需要的是两样东西：

- **tokenizer**（chatml 模板、special token id）；
- **`token_embd.weight`**（`[2048, 152064]`，Q2_K）。

词嵌入表不整体进显存，按 token id **逐行从 GGUF 文件里读出来再反量化**：一次请求只用到几十行，
省下 8 GB 的常驻。这就是"8.45 GB 的模型只花几十 MB 显存"的原因。

### 2. Talker：新增一个 arch

`qwen3omnitalker` 是一个独立的 `llm_arch`，在 `src/llama-arch.{h,cpp}` 注册，`llama-model.cpp`
里映射到 `llama_model_qwen3omnitalker`（`src/models/qwen3omnitalker.cpp`）。

它和普通 Causal LM 的差别：

| 项 | 值 |
|---|---|
| 词表 | 3072（只有 codec 码，不是文本） |
| 注意力 | Qwen3 式：`head_dim` 显式 128（≠ n_embd/n_head）、q/k 归一化、GQA 16:2、1-D NEOX rope、theta 1e6 |
| FFN | Qwen2-MoE 式：128 路由专家取 6、`norm_topk_prob`、外加一个 sigmoid 门控共享专家（768） |
| 输入 | **永远是两路嵌入相加**：文本流（thinker 投影后）+ codec 流（上一帧的码嵌入），从不直接吃 token id |
| 输出 | `codec_head`（与 `codec_embedding` 共享权重） |

### 3. Voice mmproj：投影 + MTP + 声码器

`omni_voice_q8.gguf` 一个文件塞了三样：

1. **`text_projection`**：`ResizeMLP 2048 → 2048 → 1024`（SiLU），把 thinker 的隐状态投到 talker 的 1024 维；
2. **MTP（code predictor）**：给一帧的 cb0 码，出 16 个 RVQ 码，并回馈 16 个嵌入给下一帧；
3. **Code2Wav**：72 帧窗口 → 波形。Omni 这里的码本是**扁平表**（`[n_embd, 16*2048]`，
   16 行取 **mean**），跟原 Qwen3-TTS 的 RVQ 投影不同，所以补丁里加了 `quant_decode_flat`。

## 二、prompt 怎么组装

对着 `transformers` 的 `Qwen3OmniMoeForConditionalGeneration` 抄的：

```
user 段      : text_projection(thinker_embed(ids))            ← 整段投影，不拆
assistant 段 : [h0 h1 h2 pad pad pad pad tts_bos h3]
codec 叠加   : [0  0  0  nothink think_bos think_eos speaker pad bos]
trailing     : h4 … hn + tts_eos，逐帧叠一层，叠完补 tts_pad
```

特殊 id（写死在 `config.json` 侧，GGUF 里也带着）：

| 名字 | id | 名字 | id |
|---|---|---|---|
| `im_start` | 151644 | `tts_pad` | 151671 |
| `im_end`（= bos/eos） | 151645 | `tts_bos` | 151672 |
| `system` | 8948 | `tts_eos` | 151673 |
| `user` | 872 | `assistant` | 77091 |

codec 特殊码（`codec_special_embd` 的第 0–8 行）：
`nothink 2155 / think_bos 2156 / think_eos 2157 / pad 2148 / bos 2149 / eos 2150 /
chelsie 2301 / ethan 2302 / aiden 2303`，其中 **2150 就是停止位**。

## 三、逐帧生成

```
loop:
  cb0 = argmax(talker(输入帧))            ← 贪心，想稳就把 MTP 的 top_k 设 1
  if cb0 == 2150: break
  (16 码, 回馈嵌入) = MTP(cb0)
  下一帧输入 = 回馈嵌入 + overlay(这一帧的文本/tts_pad)
  攒够 72 帧 → Code2Wav 出 72*80ms = 5.76 s 波形 → 刷给调用方
```

一帧 = 80 ms。所以 `--max-frames` 直接换算成音频时长上限（默认 600 帧 ≈ 48 s）。

## 四、踩过的坑

1. **不能把 Talker 当普通模型喂 token id**：必须走"文本嵌入 + codec 嵌入相加"，喂 id 出来是噪声。
2. **`pad` 的位置很讲究**：assistant 段的前 8 个槽里第 4–7 是 pad，tts_bos 在第 8 个（索引 7）——
   错一位，音色还在，但每个字都会拖长。
3. **codec 码本两种布局**：Qwen3-TTS 是 RVQ 投影、Omni 是扁平表取 mean。用错会出"闷响"，
   波形有能量但听不清。
4. **`mmproj` 里带 `text_projection`**，不是只给视觉用的；只按名字加载 vision 张量会缺投影矩阵。
5. **停止靠 cb0 == 2150**，不是靠 EOS token 或长度；`--max-frames` 只是保险。
6. **量化组合会掉音质**：Q8_0 talker + Q2_K 词嵌入 + F16 声码器是当前能塞进 16 GB 的组合，
   想更好就把 thinker 的词嵌入换成 Q4/Q5（只影响投影前的输入，不增加常驻显存）。

## 五、实测参考

| 句子 | 帧 | 时长 | rms |
|---|---|---|---|
| Hello world. | 11（codec_eos） | 0.88 s | 0.111 |
| Hello world. This is Qwen three Omni speaking on my own computer. | 51/52/56（三次） | 4.08/4.16/4.48 s | 0.059–0.072 |
| 你好，我是运行在本地电脑上的千问三全能模型。（chelsie） | 65 | 5.20 s | 0.086 |

首帧 cb0 序列 `1049, 196, 1914` 与 OmniLlama 在 3090 上记录的轨迹一致 —— 这是判断"prompt 组装对不对"最快的自查。
