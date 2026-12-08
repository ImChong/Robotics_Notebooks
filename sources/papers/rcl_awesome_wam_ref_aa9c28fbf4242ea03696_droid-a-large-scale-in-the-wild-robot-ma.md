# DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset

> 来源归档（RCL Awesome World-Action Models · ``docs/PAPERS.md`` / ``data/papers.json``）

- **列表：** [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- **PAPERS.md：** <https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md>
- **分组：** Datasets
- **编号：** 103/564
- **入库日期：** 2026-09-25
- **arXiv：** （无 / 非 arXiv）
- **出处：** RSS 2024
- **提交日：** —
- **论文：** <https://www.roboticsproceedings.org/rss20/p120.pdf>
- **代码：** 未在清单中标注

- **子类 / 象限：** 机器人示范与操作数据 · 跨机器人与多任务数据 · 数据采集接口 · 不适用
- **Contribution（清单）：** RCL Awesome WAM 清单收录（Datasets）；细节以原文 PDF / 项目页为准。
- **沉淀到 wiki：** [`wiki/entities/paper-rcl-ref-aa9c28fbf4242ea03696-droid-a-large-scale-in-the-wild-robot-manipulati.md`](../../wiki/entities/paper-rcl-ref-aa9c28fbf4242ea03696-droid-a-large-scale-in-the-wild-robot-manipulati.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2403.12945v2 正文及附录 A–G，含任务评测、混批及后处理相机标定。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-rcl-ref-aa9c28fbf4242ea03696-droid-a-large-scale-in-the-wild-robot-manipulati.md`](../../wiki/entities/paper-rcl-ref-aa9c28fbf4242ea03696-droid-a-large-scale-in-the-wild-robot-manipulati.md)
- 列表实体：[`wiki/entities/paper-rcl-wam-robot-learning-control-survey.md`](../../wiki/entities/paper-rcl-wam-robot-learning-control-survey.md)

## 本批核对

- **机制**　采集按 15 Hz 同步三路立体 RGB、关节、末端与夹爪状态；任务共训将目标任务和 DROID 轨迹各占半批。标定附录分别以 SAM 对 URDF 投影的 IoU、CtRNet-X 重投影误差以及改用已知深度的 DUSt3R 匹配评价。
- **评测**　主文报告约 76k 轨迹、86 项任务和 564 个独立采集场景。在附录 G 中，约 36k 提供至少一台外部相机到基座的合格标定，约 24k 提供两台；标定统计单位不能和人工去重后的 564 个采集场景直接对比。
- **适用范围**　原共训使用当时已有语言标注的首 40k 成功轨迹。几何后处理在遮挡、低重叠和杂乱画面仍可误判，Franka 上取得的结果未验证可直接迁移到其他机械臂。

- [论文页面](https://arxiv.org/abs/2403.12945v2)
- [论文 PDF](https://arxiv.org/pdf/2403.12945v2)
