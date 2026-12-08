# Taccel: Scaling Up Vision-based Tactile Robotics via High-performance GPU Simulation

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome Touch](https://github.com/sun254667/awesome-touch)
- **分组：** Tactile Simulation & Sim2Real
- **编号：** 052/065
- **入库日期：** 2026-08-10
- **arXiv：** 2504.12908
- **编号核对：** 上游清单登记的 2504.17614 经 arXiv 官方记录核对为另一篇论文《Bolt: Clothing Virtual Characters at Scale》，与本条目不符；已更正为 2504.12908《Taccel: Scaling Up Vision-based Tactile Robotics via High-performance GPU Simulation》（核对日期 2026-11-02）。
- **出处：** arXiv 2025
- **论文：** <https://arxiv.org/abs/2504.12908>
- **代码：** 未在清单中标注

- **Highlights（清单）：** High-performance simulation platform integrating IPC and ABD to model robots, tactile sensors, and objects; achieves 18-fold acceleration over real-time across thousands of parallel environments.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2504-17614-taccel-scaling-up-vision-based-tactile-robotics.md`](../../wiki/entities/paper-sa-2504-17614-taccel-scaling-up-vision-based-tactile-robotics.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2504.12908v2 正文 §1–7 及附录 A–C，含耦合能量推导和实机采集。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2504-17614-taccel-scaling-up-vision-based-tactile-robotics.md`](../../wiki/entities/paper-sa-2504-17614-taccel-scaling-up-vision-based-tactile-robotics.md)
- 列表实体：[`wiki/entities/awesome-touch.md`](../../wiki/entities/awesome-touch.md)

## 本批核对

- **机制**　机械臂连杆用 12 自由度仿射体近似刚体，凝胶用四面体 Neo-Hookean 软体。后向欧拉的增量势在同一优化中加入 IPC 接触屏障和摩擦，视觉触觉从变形状态求得。
- **评测**　H100 在双凝胶垫圆销场景的 4,096 并行环境达 915 FPS，17 片传感层的灵巧手在 256 环境为 12.67 FPS。十类机械零件以模拟数据训练时，模拟与真机分类准确率分别 86.50% 和 70.94%。
- **适用范围**　求解吞吐依赖凝胶网格、接触数量和场景。附录把 139 节点与 1,533 节点的单垫放在不同测试中，主文也列 PCG 线性求解为规模瓶颈。

- [论文页面](https://arxiv.org/abs/2504.12908v2)
- [论文 PDF](https://arxiv.org/pdf/2504.12908v2)
