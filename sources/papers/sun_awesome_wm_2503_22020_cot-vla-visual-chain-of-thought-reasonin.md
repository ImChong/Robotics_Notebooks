# CoT-VLA: Visual Chain-of-Thought Reasoning for Vision-Language-Action Models

> 来源归档（sun254667 Awesome 策展索引级）

- **通读：** 已完成
- **核对版本：** [作者原文 PDF](https://arxiv.org/pdf/2503.22020v1)（含本版本补充材料与附录，如有）。

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** 62 Joint WAM & Unified VLA-World Models
- **编号：** 189/571
- **入库日期：** 2026-08-10
- **arXiv：** 2503.22020
- **出处：** arXiv 2025
- **论文：** <https://arxiv.org/abs/2503.22020>
- **代码：** 未在清单中标注
- **项目页：** <https://cot-vla.github.io/>
- **Highlights（清单）：** Visual chain-of-thought reasoning for VLAs.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2503-22020-cot-vla-visual-chain-of-thought-reasoning-for-vi.md`](../../wiki/entities/paper-sa-2503-22020-cot-vla-visual-chain-of-thought-reasoning-for-vi.md)

---

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2503-22020-cot-vla-visual-chain-of-thought-reasoning-for-vi.md`](../../wiki/entities/paper-sa-2503-22020-cot-vla-visual-chain-of-thought-reasoning-for-vi.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)

## 原文通读补记（2026-12-07）

- §3／算法 1：基于 7B VILA-U，由当前观测和指令先自回归生成子目标视觉 token，再全注意力解码短动作块，执行后重新观测。无动作标签视频参与预训练，不取代下游机器人示范。
- §4 表 1：LIBERO 四套件按 3 个种子、每个 500 回合比较；长程套件 69.0%。表 3 的两项 OOD 真机任务中，用演示的真实目标图替换生成图后均提升 40 个百分点，但每种条件每项仅 5 次。
- §5 与附录 §6：10 动作块的设置平均约慢 7 倍，主要因为要先生成 256 个图像 token；动作块边界可能不连续，块内缺乏高频反馈。补充材料列出 OXE、Something-Something 和 EPIC-KITCHENS-100 的混合权重与预测跨度。
