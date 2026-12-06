# NOTICE —— 第三方来源、许可与引用

本仓库的原创部分（`llama/tools/omni-tts/`、`server/`、`scripts/`、`web/`、文档）按根目录
[LICENSE](LICENSE) 的 MIT 条款发布。

下面列出的部分来自其他项目，各自保留原始版权与许可。**删掉本文件或其中的声明再分发是不合规的。**

---

## 1. tc-mb/llama.cpp-omni（MIT）

- 仓库：https://github.com/tc-mb/llama.cpp-omni
- 许可：MIT，`Copyright (c) 2023-2026 The ggml authors` + `Copyright (c) 2026 tc-mb`
- 本仓库用到的部分：
  - `llama/src/models/qwen3omnitalker.cpp` —— 源自该仓库同名文件（约 89% 行一致），
    本仓库改动集中在 API 版本适配与注释。源文件头部本身就写着 *"port of OmniLlama 5b-1"*，这条链路保留。
  - `llama/tools/gguf/extract_talker_from_unified.py`、`extract_voice_from_unified.py` ——
    源自该仓库 `tools/talker-test/`，只改了顶部的输入/输出路径变量。
  - `llama/tools/omni-voice-test/` —— 同源的诊断小工具。
- 该仓库是 [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) 的分支，底座部分同样 MIT。

## 2. dgracey01/OmniLlama（参考实现，仓库未附许可证）

- 仓库：https://github.com/dgracey01/OmniLlama
- 状态：**该仓库没有 LICENSE 文件**（截至 2026-12 的快照）。默认版权归作者所有，
  所以本仓库**不复制它的代码**，只把它作为参考实现与校准依据引用：
  - Thinker → Talker → MTP → Code2Wav 的整体结构、chatml prompt 组装、
    `quant_decode_flat` 用 16 行 mean 而不是 RVQ 投影 —— 都拿它的 `docs/`、`src/` 对照验证过。
  - 上面第 1 条里 tc-mb 的文件头部也注明源自它。
- 引用它的名字属于学术/工程惯例的致谢，不构成对其代码的再许可。
- 如果你要在此基础上做商业化分发，建议先联系作者确认许可；或者把相关实现重写成只依据
  Qwen 官方 `transformers` 建模代码（Apache-2.0）的版本。

## 3. Qwen3-Omni（模型与论文，Apache-2.0）

- 代码：https://github.com/QwenLM/Qwen3-Omni
- 论文：*Qwen3-Omni Technical Report* —— https://arxiv.org/abs/2509.17765
- 权重：https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct （Apache-2.0）
- 本仓库只调用权重、不附带权重；chatml 模板、codec 特殊 token id、codec 码本布局均以其 `config.json`
  与官方建模代码为准。若你要再分发量化后的 GGUF，请一并保留 Apache-2.0 的 NOTICE 与出处说明。

## 4. ggml-org/llama.cpp（MIT）

- 仓库：https://github.com/ggml-org/llama.cpp
- 许可：MIT，`Copyright (c) 2023-2026 The ggml authors`
- `llama/patches/0001-omni-tts-support.patch` 是对它的修改（新增约 113 行，不改已有行为）。
  该补丁同样以 MIT 发布；分发打过补丁的二进制时，请保留其 LICENSE。

---

## 引用（如果你在文章里提到这套实现）

```
Qwen3-Omni local voice stack on llama.cpp.
Built on tc-mb/llama.cpp-omni (MIT), referencing dgracey01/OmniLlama,
with Qwen3-Omni (Alibaba Qwen team, arXiv:2509.17765) as the model.
```
