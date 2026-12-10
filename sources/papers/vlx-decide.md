# VLX-Decide: A System One Model for Multimodal Agents across Digital and Physical Environments

- **类型：** paper
- **机构：** Om AI Research
- **原文：** [arXiv 2612.11416v1](https://arxiv.org/abs/2612.11416v1) · [HTML](https://arxiv.org/html/2612.11416v1) · [PDF](https://arxiv.org/pdf/2612.11416v1)
- **代码：** https://github.com/om-ai-lab/VLX-Decide
- **核对范围：** 2612.11416v1，14 页；方法、实验、局限与随文附录，重点见下列对应页。
- **通读：** 已完成

## 核心摘录

1. §3–5 将选项、二元验证和序数输出规范成候选决策问题，Mixture of Readouts 融合答案代码与基于候选表征的匹配分数。候选可含截图区域或从外部生成的机器人轨迹，不从像素直接合成低层动作。 对 wiki 的映射：[详情](../../wiki/entities/paper-vlx-decide.md#核心原理)。
2. §6–7 MADI6 为机会校正的百分制分数，27B 为 85.9、2B 为 80.4、D3-ultra 为 71.2；多候选 +4.1 点来自文本受控实验，均不代表真机成功率。部署先检查候选覆盖、候选顺序敏感性及选错后的拒绝机制。 对 wiki 的映射：[详情](../../wiki/entities/paper-vlx-decide.md#评测)。
3. 官方仓仅说明与图表，未发布模型入口及权重。 对 wiki 的映射：[详情](../../wiki/entities/paper-vlx-decide.md#工程实践)。
