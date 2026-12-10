# CQDC-Warp: GPU-Accelerated Differentiable Quasi-Dynamic Simulation for Contact-Rich Manipulation

- **核对范围：** 已通读 arXiv:2610.21349 PDF 全文（pdftotext 提取与正文核对）及仓库入口（如有）。
- **通读：** 已完成

> 来源归档（paper）

- **标题：** CQDC-Warp: GPU-Accelerated Differentiable Quasi-Dynamic Simulation for Contact-Rich Manipulation
- **中文标题：** CQDC-Warp：面向复杂接触操作的 GPU 加速可微准动态仿真
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.21349>
- **入库日期：** 2026-10-21
- **线索来源：** [公众号综述（33 篇 Manipulation）](../raw/wechat_senlanke_manipulation_33_papers_2026-10-12_16.md)（具身运控lab，2026-10-20）
- **一句话说明：** GPU 批量可微准动态仿真器，用于接触引导的 MPC 轨迹优化。
- **沉淀到 wiki：** [`wiki/entities/paper-cqdc-warp-differentiable-quasi-dynamic.md`](../../wiki/entities/paper-cqdc-warp-differentiable-quasi-dynamic.md)

## 摘要要点（arXiv 摘要页）

- 基于梯度的接触规划需要同时优化运动与接触决策，且多数规划器在 CPU 上运行。
- 摘要报告：17,408 次试验中 79.8% 成功率，对照 CFree 73.7%、IMPACT 65.2%（Allegro 17 物体手内旋转）。

## 开源状态

- **未核查代码**：arXiv 摘要页未列代码链接。
