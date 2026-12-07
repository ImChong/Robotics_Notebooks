# LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models

> 来源归档（RCL Awesome World-Action Models · ``docs/PAPERS.md`` / ``data/papers.json``）

- **列表：** [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- **PAPERS.md：** <https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md>
- **分组：** Benchmarks & simulators
- **编号：** 030/564
- **入库日期：** 2026-09-25
- **arXiv：** 2510.13626
- **出处：** 2025
- **提交日：** 2025-10-15
- **论文：** <https://arxiv.org/abs/2510.13626>
- **代码：** 未在清单中标注

- **子类 / 象限：** 机器人操作基准 · 鲁棒性与泛化评测 · 不适用
- **Contribution（清单）：** RCL Awesome WAM 清单收录（Benchmarks & simulators）；细节以原文 PDF / 项目页为准。
- **沉淀到 wiki：** [`wiki/entities/paper-rcl-2510-13626-libero-plus-in-depth-robustness-analysis-of-visi.md`](../../wiki/entities/paper-rcl-2510-13626-libero-plus-in-depth-robustness-analysis-of-visi.md)

---

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-rcl-2510-13626-libero-plus-in-depth-robustness-analysis-of-visi.md`](../../wiki/entities/paper-rcl-2510-13626-libero-plus-in-depth-robustness-analysis-of-visi.md)
- 列表实体：[`wiki/entities/paper-rcl-wam-robot-learning-control-survey.md`](../../wiki/entities/paper-rcl-wam-robot-learning-control-survey.md)

## 原文复核（2026-12-07）

- **通读：** 已完成
- **原文版本：** [arXiv:2510.13626v3 PDF](https://arxiv.org/pdf/2510.13626v3)（32 页）
- **方法、实验和局限：** §3–8 与附录：分开扰动物体布局、背景、光照、视角、机械臂初态、指令和传感器噪声。附录 A–C 给出扰动参数和筛选，D 说明训练扩增，F 检验组合扰动与独立性假设。表 2 的 79.6% 为加扩增轨迹后训练所得，非原版即达；摄像机鲁棒性 92.8% 也是该仿真模型配置下的数值。语言的改写与换目标并非同一测试；成功率下降不能单独证明基座模型未理解语言。
- **复核边界：** 仅核对论文报告与附录，不代表重跑了实验。
