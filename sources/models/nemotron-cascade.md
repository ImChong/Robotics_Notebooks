# NVIDIA Nemotron-Cascade 官方模型、模板与数据发布

- **官方合集：** [NVIDIA Nemotron-Cascade](https://huggingface.co/collections/nvidia/nemotron-cascade)
- **关联原文：** [论文 v2](../papers/nemotron-cascade-arxiv-2512-13607.md)
- **模型：** [8B 双模式](https://huggingface.co/nvidia/Nemotron-Cascade-8B/tree/276a779fe0c1fe2d63a68fd573fec7b4b0a1907e) · [8B-Thinking](https://huggingface.co/nvidia/Nemotron-Cascade-8B-Thinking/tree/922c4fe0b33248fa02d2ed450046755f6442e638) · [14B-Thinking](https://huggingface.co/nvidia/Nemotron-Cascade-14B-Thinking/tree/8aa18a07ea16c52261675f766ed2ea3ec80ea841)。
- **数据及中间产物：** 合集列出分段 SFT 数据、数学和软件工程等 RL 数据、奖励模型与部分中间检查点；应按各卡片核对许可。
- **许可：** 8B 模型卡列 NVIDIA Open Model License，不应把 Qwen 底座许可等同于本模型的发布许可。
- **核对范围：** 作者模型卡、版本化文件、8B 的实际 tokenizer_config.json 聊天模板，以及官方合集中的数据与检查点条目。
- **通读：** 已完成

## 发布边界

官方 8B 模型卡给出 Transformers 推理和模板调用，已静态核对模板在最后一轮注入模式标记。报告 §4.1.2 使用 verl；未核实本文全部阶段的专用训练入口和端到端配方均能从同一发布复现。公开的模型、样例和数据不是一个完整的训练运行仓库。本次没有下载权重、运行模型或复训。
