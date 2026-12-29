# SuperSafe: Safe Humanoid Whole-Body Control via Constrained Reinforcement Learning

- **原文：** [arXiv:2612.22962v1](https://arxiv.org/abs/2612.22962v1) · [PDF](https://arxiv.org/pdf/2612.22962v1) · [HTML](https://arxiv.org/html/2612.22962v1)，2026-12-14。
- **作者：** Sangli Teng、Huixuan Cheng（共同一作）、Andy Yat Ho Liu、Qiayuan Liao、Koushil Sreenath；UC Berkeley。
- **核对范围：** 2026-12-29 通读完整10页§I–VIII、Algorithm1、表I–IV、图1–5及参考文献；补查12月23日新公开仓库。
- **通读：** 已完成

## 核读要点

- 安全约束写成每步h≤0，J为折扣跟踪代价；epigraph内层最小化max(H,J-z)，外层找最小可行z，非拉格朗日乘子不断增大的加权奖励。H为最坏约束值。
- 模型从仿真真实转移训练，再用冻结可微模型BPTT优化预算条件actor；跟踪和安全双critic，剩余预算按(z-l)/γ更新。训练时特权状态求预算目标，蒸馏部分观测预算网络；部署先预算再动作。
- 29DoF G1，4096仿真环境，40 LAFAN1参考，评测2048环境。表II多动作策略两设置避障率88.8%/90.6%，ResSafe37.0/4.2%；五动作同条件90.8/93.5%。全局根误差可能受未观测位置漂移影响。真机展示外部动捕条件下的全身避障，不是广泛任务统计。
- 表III两仿真设置候选集内碰撞8.53/12.04%，集外59.44/60.16%，并非零碰撞。表IV候选集覆盖率定义为成功避障中被纳入集合的比例（非所有初始状态），SuperSafe97.2%、EFPPO21.4%；集合内碰撞6.14 vs3.22%，整体8.54 vs47.29%，不能仅比较集合内误差。近似模型、随机化、critic及策略误差均破坏严格证明。
- 新发布代码另有现实原地追踪16动作配置，不能把论文40动作仿真/真机描述等同开源16动作部署配置。部署ONNX不含机器人接入程序；参见源码归档。

[知识页](../../wiki/entities/paper-supersafe-humanoid.md)
