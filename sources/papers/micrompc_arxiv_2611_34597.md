# μMPC：Koopman 预编译加速非线性与世界模型控制 / Microsecond-Scale Nonlinear and World Model Control from Edge to GPU via Koopman-Linearized Precompilation

- **作者：** Devesh Nath、Glen Chou
- **机构：** 佐治亚理工学院（Georgia Institute of Technology）
- **版本：** arXiv:2611.34597v1，2026-11-25。
- **原文：** [摘要](https://arxiv.org/abs/2611.34597) · [HTML](https://arxiv.org/html/2611.34597v1) · [PDF](https://arxiv.org/pdf/2611.34597v1)
- **项目：** [作者项目页与代码归档](../repos/micrompc.md)
- **核对范围：** v1 正文、Koopman/QP 消元、原始–对偶迭代、训练消融、表 I–VIII、真机与总闭环延迟；对照项目页和源码。
- **通读：** 已完成

## 方法与证据

- Koopman 模型在提升空间中采用线性动态，将已知初始状态与控制的有限时域映射预编译到输出；QP 决策只保留 H × 每步控制维数，并缓存固定原始算子。
- 变化的目标和约束更新不必重新分解固定系统；非线性障碍约束仍需局部线性化，有限迭代时不等于原始非线性约束均安全满足。
- 表 I 平面四旋翼桌面 CPU 仅控制约束、H=35 的中位求解 0.023 ms。Crazyflie 无约束 H=75 实际飞行求解 24.57 ms；含状态采集、无线和遥测的完整实验环约 15 Hz。
- 表 VII 的 4096 维四足控制在 H=25 的 4.472 ms 含参考生成和编码；同一表 H=100 为 13.295 ms，避障案例 §V-D.2 端到端为 28.18 ms。
- 表 VIII 的 2048 维潜空间视觉规划：双臂绳索 0.725 ms、94%，Reacher 0.427 ms、62%；作者将求解时间与任务成功率分列。真实 Kuka 方块另报告每次求解 0.483 ± 0.130 ms。

- **Wiki：** [μMPC](../../wiki/entities/paper-micrompc.md)
