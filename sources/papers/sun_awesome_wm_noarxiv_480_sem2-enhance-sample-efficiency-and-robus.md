# SEM2: Enhance Sample Efficiency and Robustness of End-to-End Urban Autonomous Driving via Semantic Masked World Model

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** 82 Autonomous Driving
- **编号：** 480/571
- **入库日期：** 2026-08-10
- **arXiv：** （无 / 非 arXiv）
- **出处：** IEEE Trans. 2024
- **论文：** <https://ieeexplore.ieee.org/abstract/document/10538211/>
- **代码：** 未在清单中标注

- **Highlights（清单）：** Enhances sample efficiency and robustness via semantic masked world models.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-wm-480-sem2-enhance-sample-efficiency-and-robustness-of.md`](../../wiki/entities/paper-sa-wm-480-sem2-enhance-sample-efficiency-and-robustness-of.md)

---

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-wm-480-sem2-enhance-sample-efficiency-and-robustness-of.md`](../../wiki/entities/paper-sa-wm-480-sem2-enhance-sample-efficiency-and-robustness-of.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)

## 固定原文复核 · 2026-12-12

- **原文：** <https://arxiv.org/pdf/2210.04017v4>
- **核对范围：** 语义滤波与多源采样、CARLA Town 3 协议、表 I–II 与噪声实验。
- **通读：** 已完成

- **结果边界：** Town 3 随机路段成功率为 SEM2 79.7±2.6%、去多源 64.7±2.9%、DreamerV2 51.0±2.9%；选定路口是另一场评测，不能合并分母。
- **复核注意：** 结果来自仿真；未验证公共道路驾驶。训练引入额外语义监督，不能简单归因于扩大采样量。
