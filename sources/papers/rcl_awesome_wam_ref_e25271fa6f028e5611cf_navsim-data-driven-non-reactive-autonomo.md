# NAVSIM: Data-Driven Non-Reactive Autonomous Vehicle Simulation and Benchmarking

> 来源归档（RCL Awesome World-Action Models · ``docs/PAPERS.md`` / ``data/papers.json``）

- **列表：** [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- **PAPERS.md：** <https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md>
- **分组：** Benchmarks & simulators
- **编号：** 039/564
- **入库日期：** 2026-09-25
- **arXiv：** （无 / 非 arXiv）
- **出处：** NeurIPS 2024 Datasets and Benchmarks Track
- **提交日：** —
- **论文：** <https://proceedings.neurips.cc/paper_files/paper/2024/file/32768f7faf1995026ef9821c696f3404-Paper-Datasets_and_Benchmarks_Track.pdf>
- **代码：** 未在清单中标注

- **子类 / 象限：** 自动驾驶基准 · 评测协议与诊断 · 驾驶仿真 · 不适用
- **Contribution（清单）：** RCL Awesome WAM 清单收录（Benchmarks & simulators）；细节以原文 PDF / 项目页为准。
- **沉淀到 wiki：** [`wiki/entities/paper-rcl-ref-e25271fa6f028e5611cf-navsim-data-driven-non-reactive-autonomous-vehic.md`](../../wiki/entities/paper-rcl-ref-e25271fa6f028e5611cf-navsim-data-driven-non-reactive-autonomous-vehic.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2406.15349v2 正文 §1–5 与 NeurIPS 2024 官方补充材料 §1–7。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-rcl-ref-e25271fa6f028e5611cf-navsim-data-driven-non-reactive-autonomous-vehic.md`](../../wiki/entities/paper-rcl-ref-e25271fa6f028e5611cf-navsim-data-driven-non-reactive-autonomous-vehic.md)
- 列表实体：[`wiki/entities/paper-rcl-wam-robot-learning-control-survey.md`](../../wiki/entities/paper-rcl-wam-robot-learning-control-survey.md)

## 本批核对

- **机制**　首帧只查询一次策略，固定四秒轨迹，由 LQR 与自行车模型以 10 Hz 跟踪并回放其他车辆。PDMS 用责任碰撞与可行驶区作乘项，再按 5:5:2 加权进度、TTC 和舒适度。
- **评测**　navtest 中 TransFuser 与 PARA-Drive 均为 84.0 PDMS，LTF 为 83.8，人工轨迹为 94.8。附录区分私有竞赛 Hydra-MDP 的 92.7 与公开 navtest v1.1 的 91.3。
- **适用范围**　非反应式回放无法反映交互或闭环误差积累，未覆盖红绿灯等规则；附录的 UniAD 优化消融表勾选与说明方向冲突，复现需核对代码。

- [论文页面](https://arxiv.org/abs/2406.15349v2)
- [论文 PDF](https://arxiv.org/pdf/2406.15349v2)
- [NeurIPS 2024 官方补充材料](https://proceedings.neurips.cc/paper_files/paper/2024/file/32768f7faf1995026ef9821c696f3404-Supplemental-Datasets_and_Benchmarks_Track.pdf)
