# FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry

> 来源归档（RCL Awesome World-Action Models · ``docs/PAPERS.md`` / ``data/papers.json``）

- **列表：** [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- **PAPERS.md：** <https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md>
- **分组：** Related resources
- **编号：** 205/564
- **入库日期：** 2026-09-25
- **arXiv：** 2408.14035
- **出处：** IEEE Transactions on Robotics
- **提交日：** —
- **论文：** <https://ieeexplore.ieee.org/document/10757429/>
- **代码：** <https://github.com/hku-mars/FAST-LIVO2>

- **子类 / 象限：** 三维表示与状态估计 · 不适用
- **Contribution（清单）：** RCL Awesome WAM 清单收录（Related resources）；细节以原文 PDF / 项目页为准。
- **沉淀到 wiki：** [`wiki/entities/paper-rcl-2408-14035-fast-livo2-fast-direct-lidar-inertial-visual-odo.md`](../../wiki/entities/paper-rcl-2408-14035-fast-livo2-fast-direct-lidar-inertial-visual-odo.md)

---

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-rcl-2408-14035-fast-livo2-fast-direct-lidar-inertial-visual-odo.md`](../../wiki/entities/paper-rcl-2408-14035-fast-livo2-fast-direct-lidar-inertial-visual-odo.md)
- 列表实体：[`wiki/entities/paper-rcl-wam-robot-learning-control-survey.md`](../../wiki/entities/paper-rcl-wam-robot-learning-control-survey.md)

## 原文复核（2026-12-07）

- **通读：** 已完成
- **原文版本：** [arXiv:2408.14035v2 PDF](https://arxiv.org/pdf/2408.14035v2)（30 页）
- **方法、实验和局限：** 方法、实验与补充消融：先重组扫描和传播 IMU 状态，再对点到平面与图像块直接光度残差顺序更新；地图共用体素结构并维护参考图像块。表 II 是位移 RMSE；表 III 的 Hilti’22 Construction Ground 报告 36.52 ms（LiDAR 20.44 / 图像 15.05 ms），ARM 一列为 96.12 ms，不是平均控制延迟。附录分别对仿射变换、图像块更新和 ESIKF 顺序更新做消融。精度随场景退化、初始化和传感器配置而变，不是任意条件下保证。
- **复核边界：** 仅核对论文报告与附录，不代表重跑了实验。
