# StyleWarp: Phase-Aligned Gait Models for Stylized, Velocity-Controllable Robot Locomotion

- **类型：** paper
- **作者：** David Müller、Sammy Christen、Dario Mylonopoulos、Moritz Bächer
- **机构：** Disney Research Imagineering
- **提交日期：** 2026-12-03
- **论文：** [arXiv v1](https://arxiv.org/abs/2612.06111v1) · [PDF](https://arxiv.org/pdf/2612.06111v1) · [HTML](https://arxiv.org/html/2612.06111v1)
- **核对范围：** 通读 v1 PDF 的引言、相关工作、§III–V 步态与策略、§VI–VII 设置、表 IV–VI、消融、硬件与限制；未见官方运行仓库或检查点。
- **通读：** 已完成

## 技术摘录

1. 学习相位而不是简单补帧，将步态周期的支撑相对齐；映射：核心机制。
2. 速度命令和相位驱动参考，潜变量条件的 PPO 产生关节位置目标；映射：工程实践。
3. 硬件验证只涉及 BDX、Olaf、四足，SMPL 人形仅仿真；映射：实验与评测。

对应 [StyleWarp](../../wiki/entities/paper-stylewarp.md)。
