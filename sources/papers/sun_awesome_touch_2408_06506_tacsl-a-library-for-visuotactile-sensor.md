# TacSL: A Library for Visuotactile Sensor Simulation and Learning

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome Touch](https://github.com/sun254667/awesome-touch)
- **分组：** Tactile Simulation & Sim2Real
- **编号：** 051/065
- **入库日期：** 2026-08-10
- **arXiv：** 2408.06506
- **出处：** IEEE TRO 2025
- **论文：** <https://arxiv.org/abs/2408.06506>
- **代码：** 未在清单中标注

- **Highlights（清单）：** GPU-based visuotactile sensor simulation over 200× faster than prior SOTA within Isaac Simulator; asymmetric actor-critic distillation (AACD) for sim-to-real transfer.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2408-06506-tacsl-a-library-for-visuotactile-sensor-simulati.md`](../../wiki/entities/paper-sa-2408-06506-tacsl-a-library-for-visuotactile-sensor-simulati.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2408.06506v2 正文与附录 A–G，含标定、部署随机化、资产消融和触觉可视化。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2408-06506-tacsl-a-library-for-visuotactile-sensor-simulati.md`](../../wiki/entities/paper-sa-2408-06506-tacsl-a-library-for-visuotactile-sensor-simulati.md)
- 列表实体：[`wiki/entities/awesome-touch.md`](../../wiki/entities/awesome-touch.md)

## 本批核对

- **机制**　PhysX TGS 求解物理步进，随后在预定义触点网格以惩罚式力场模拟方向，光学输出从触面深度经标定的多项式查找表生成。用已知砝码比较模拟与实物压痕面积来定柔顺刚度范围。
- **评测**　附录 IX 中三尺寸通用插入策略针对 m8、m12、m16 的成功率分别为 80.5%、90.6%、92.2%，专用策略为 75.8%、82.8%、88.3%。边缘实验比较归一化剪切方向。
- **适用范围**　文中的采用范围 κ=[150,350] 来自指定 GEL 接触校准，换凝胶、相机或传感器型号需重配。力场后处理的采样点与动力学求解器接触点不同。

- [论文页面](https://arxiv.org/abs/2408.06506v2)
- [论文 PDF](https://arxiv.org/pdf/2408.06506v2)
