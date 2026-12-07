# ParticleFormer: A 3D Point Cloud World Model for Multi-Object, Multi-Material Robotic Manipulation

> 来源归档（sun254667 Awesome 策展索引级）

- **通读：** 已完成
- **核对版本：** [作者原文 PDF](https://arxiv.org/pdf/2506.23126v4)（含本版本补充材料与附录，如有）。

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** 812 Manipulation
- **编号：** 318/571
- **入库日期：** 2026-08-10
- **arXiv：** 2506.23126
- **出处：** arXiv 2025
- **论文：** <https://arxiv.org/abs/2506.23126>
- **代码：** 未在清单中标注
- **项目页：** <https://suninghuang19.github.io/particleformer_page/>
- **Highlights（清单）：** 3D point cloud world model for multi-object, multi-material robotic manipulation.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2506-23126-particleformer-a-3d-point-cloud-world-model-for.md`](../../wiki/entities/paper-sa-2506-23126-particleformer-a-3d-point-cloud-world-model-for.md)

---

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2506-23126-particleformer-a-3d-point-cloud-world-model-for.md`](../../wiki/entities/paper-sa-2506-23126-particleformer-a-3d-point-cloud-world-model-for.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)

## 原文通读补记（2026-12-07）

- §3：把场景采样成物体与工具粒子，经 Transformer 软交互预测位移，而非依赖固定离散图邻居；混合损失兼顾粒子对应和整体几何，预测可用于模型预测控制。
- §4 表 1：多材料仿真中的 Rope Maneuver，完整模型 MSE 0.0013，去混合损失 0.0037，GBND 0.0069；DINO-WM 不输出粒子对应，所以表中没有它的 MSE。混合损失不是每一项点云距离都最优，例如 Cloth Gathering 的 CD 为 0.096，去混合损失为 0.082。
- 附录 A–C 区分真实控制与数据记录、单材料预测与多材料评测，并呈现额外可视化／控制结果。局限段落明确按场景训练且依赖外部分割，未证明跨环境或跨机器人通用。
