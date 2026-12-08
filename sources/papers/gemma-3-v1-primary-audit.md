# Gemma 3 Technical Report

- **类型：** 论文原文
- **原文：** <https://arxiv.org/html/2503.19786v1>
- **通读：** 已完成
- **核对范围：** 正文的模型架构、预训练、后训练及评测；附录的视觉、长上下文和多语言结果。

## 原文核对

Gemma Team 发布 1B 文本模型及 4B/12B/27B 图文模型；1B 为 32K，其余为 128K。局部与全局注意力按 5:1 交错。图文模型共享冻结的 SigLIP 视觉编码器，常规图像表示压到 256 视觉 token；推理时可选 Pan & Scan 额外处理局部图块。附表 15：27B IT 的 RULER 128K 为 66.0，而 27B PT 为 72.9，不能把支持长度当成可靠的长程检索。

对应[知识页](../../wiki/entities/paper-rcl-2503-19786-gemma-3-technical-report.md)。
