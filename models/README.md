# 权重放这里

运行时默认从这个目录找文件（可以用 `OMNI_MODELS_DIR` 指到别处）：

| 文件 | 大小 | 从哪来 |
|---|---|---|
| `qwen3-omni-30b-instruct.gguf` | ~8.4 GB | `Qwen/Qwen3-Omni-30B-A3B-Instruct` 转 GGUF（Q4 左右即可，只用到词表与词嵌入） |
| `omni_talker_q8.gguf` | ~3.1 GB | 从 unified 权重里抠：`llama/tools/gguf/extract_talker_from_unified.py` |
| `omni_voice_q8.gguf` | ~0.8 GB | 同上：`extract_voice_from_unified.py` |

权重不进仓库（`.gitignore` 已挡 `*.gguf`）。许可跟随 Qwen（Apache-2.0），再分发请保留出处。
