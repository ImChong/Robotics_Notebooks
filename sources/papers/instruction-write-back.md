# Steering Frozen Vision-Language-Action Policies via Training-Free Instruction Write-Back

- **类型：** paper
- **作者或维护者：** Yu-Fan Lin、Chih-Chung Hsu、Xin Li、Ming-Ching Chang
- **机构：** 纽约州立大学奥尔巴尼分校、国立阳明交通大学
- **核对范围：** arXiv v1 正文 §§1–6，核对公式 1–2 及附录 A–O 中的试验协议、分层测量、对照与失败边界。
- **通读：** 已完成
- **原文：** [摘要](https://arxiv.org/abs/2612.14234v1) · [PDF](https://arxiv.org/pdf/2612.14234v1) · [HTML](https://arxiv.org/html/2612.14234v1)
- **项目页：** https://vanlinlin.github.io/instruction-writeback/

## 核心摘录

1. 比较目标指令与中性提示得到视觉 KV 的差分，再按固定尺度回写给冻结的动作专家。论文区分图像 KV 带指令信号的架构与信号主要留在文本内的架构，后者不能套用同样结论。 对 wiki 的映射：[核心原理](../../wiki/entities/paper-instruction-write-back.md#核心原理)。
2. 指定杯子留出起点的成功率从 61/120（50.8%）到 113/120（94.2%）；LIBERO-CF 三套平均 11.4% 到 22.8%，但原版 LIBERO 损失 4.05 个百分点。随机同范数方向未带来同样效果。 对 wiki 的映射：[评测与证据](../../wiki/entities/paper-instruction-write-back.md#评测与证据)。
3. 结果来自 LIBERO 仿真，中性提示有人工/规则准备，效果不能外推至真机或不兼容的注意力架构。 对 wiki 的映射：[局限与风险](../../wiki/entities/paper-instruction-write-back.md#局限与风险)。
