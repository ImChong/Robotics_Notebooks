# ReKep: Spatio-Temporal Reasoning of Relational Keypoint Constraints for Robotic Manipulation

> 来源归档（Awesome-Affordance-Learning 策展索引级）

- **列表：** [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)
- **分组：** Action（Architecture: Hierarchical model；Affordance Usage: explicit；Action Subcategory: Hierarchical affordance-to-action）
- **入库日期：** 2026-10-23
- **arXiv：** 2409.01652
- **出处：** CoRL 2024
- **方法名（清单标注）：** ReKep
- **论文：** <https://arxiv.org/abs/2409.01652>
- **代码：** 清单未标注（需到论文 / 项目页核实）
- **沉淀到 wiki：** [`wiki/entities/paper-aff-2409-01652-rekep-spatio-temporal-reasoning-of-relational-keypoint-c.md`](../../wiki/entities/paper-aff-2409-01652-rekep-spatio-temporal-reasoning-of-relational-keypoint-c.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2409.01652v2 正文及附录 A.1–A.14，含硬件、求解器、OmniGibson 比较和长程失败。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 清单未列；入库时未逐篇打开项目页核查，以原文为准 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-aff-2409-01652-rekep-spatio-temporal-reasoning-of-relational-keypoint-c.md`](../../wiki/entities/paper-aff-2409-01652-rekep-spatio-temporal-reasoning-of-relational-keypoint-c.md)
- 技术地图：[`wiki/overview/affordance-awesome-technology-map.md`](../../wiki/overview/affordance-awesome-technology-map.md)

## 本批核对

- **机制**　DINOv2 与 SAM 从 RGB-D 提议 3D 关键点，VLM 把语言任务转成阶段终点和路径约束。首轮全局搜索接局部 SLSQP，后续用上次结果热启动，持续跟踪并在路径约束破坏时回退。
- **评测**　附录 A.12 的倒茶仿真对未见位姿和对象分别为 68% 与 72%，对应模仿基线为 31% 与 14%。真机双臂服装评测单列生成策略质量及在正确策略下的执行成功。
- **适用范围**　十阶段早餐托盘实验需要人工标注关键点及约束，并改为在阶段开头检测。可变形物体实验关闭碰撞检查，优化器在末端任务空间工作。

- [论文页面](https://arxiv.org/abs/2409.01652v2)
- [论文 PDF](https://arxiv.org/pdf/2409.01652v2)
