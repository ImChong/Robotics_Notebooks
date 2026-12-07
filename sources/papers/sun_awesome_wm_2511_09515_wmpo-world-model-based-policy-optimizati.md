# WMPO: World Model-based Policy Optimization for Vision-Language-Action Models

> 来源归档（sun254667 Awesome 策展索引级）

- **通读：** 已完成
- **核对版本：** [作者原文 PDF](https://arxiv.org/pdf/2511.09515v1)（含本版本补充材料与附录，如有）。

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** 63 World Models for VLA Training & Evaluation Combining Paradigms
- **编号：** 231/571
- **入库日期：** 2026-08-10
- **arXiv：** 2511.09515
- **出处：** arXiv 2025
- **论文：** <https://arxiv.org/abs/2511.09515>
- **代码：** 未在清单中标注
- **项目页：** <https://wm-po.github.io>
- **Highlights（清单）：** World model-based policy optimization for VLAs.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2511-09515-wmpo-world-model-based-policy-optimization-for-v.md`](../../wiki/entities/paper-sa-2511-09515-wmpo-world-model-based-policy-optimization-for-v.md)

---

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2511-09515-wmpo-world-model-based-policy-optimization-for-v.md`](../../wiki/entities/paper-sa-2511-09515-wmpo-world-model-based-policy-optimization-for-v.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)

## 原文通读补记（2026-12-07）

- §3／附录 A：以策略自身的行为轨迹适配动作条件视频模型、用它滚动生成新策略轨迹，再以二元视频奖励做组内相对更新；附录伪代码跳过全成或全败的组。奖励是模型输出，不是真实任务裁判。
- §4 表 1：MimicGen 四项任务平均，基础策略 33.6%，预算 128 时 WMPO 47.1%，预算 1,280 时 57.6%；预算是用于优化的完整轨迹数，不是评测回合数。各任务另用 128 个初始状态进行评测。
- §4.6 与附录 C：真机仅测方环插杆，30 次评测中基础、DPO、WMPO 分别为 53%、60%、70%；此前已采 200 条专家示范与 128 条基础策略真机轨迹。零新增交互只描述适配之后的优化阶段，不能说没有真机数据。
