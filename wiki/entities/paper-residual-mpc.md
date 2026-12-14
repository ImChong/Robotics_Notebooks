---
type: entity
project_id: residual-mpc
tags: [paper, humanoid, locomotion, reinforcement-learning, mpc]
status: complete
updated: 2026-12-14
arxiv: "2510.12717"
doi: "10.1109/TRO.2026.3721669"
venue: "IEEE Transactions on Robotics"
summary: "在强化学习采样回路内逐步求解批量 MPC，再由策略修正控制输出。"
sources:
  - ../../sources/papers/residual-mpc-arxiv-2510-12717.md
original:
  - ../../sources/papers/residual-mpc-arxiv-2510-12717.md
related:
  - ../methods/model-predictive-control.md
  - ../methods/residual-policy-learning.md
---

# Residual MPC：融合强化学习与 GPU 并行模型预测控制 / Residual MPC: Blending Reinforcement Learning With GPU-Parallelized Model Predictive Control

## 一句话定义

在训练时的每一步都运行 MPC，给出名义动作和预测，再让学习策略根据实际状态和预测输出补偿。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| MPC | Model Predictive Control | 滚动优化，提供名义控制 |
| PPO | Proximal Policy Optimization | 从混合控制器的仿真轨迹学习残差 |
| ADMM | Alternating Direction Method of Multipliers | 批量求解二次规划的迭代方法 |

## 为什么重要

不同于离线模仿 MPC，学习器在采样时能看到预测控制器对当前状态的反应；但也必须承担每个环境、每个采样步在线求解的成本。

## 核心原理

CusADi 将符号函数编译为 CUDA 核，cuDSS 处理稀疏线性系统的分解与回代。论文比较三种拼接：修改 MPC 的关节目标；策略输出关节目标后经 PD 转力矩再叠加；策略直接输出残差力矩再叠加。三者不是一个动作空间，也不能假设零初始化都等价于零力矩。

```mermaid
flowchart LR
  A["仿真状态与目标"] --> B["GPU 批量求解 MPC"]
  A --> C["残差策略"]
  B -->|预测| C
  B -->|名义命令| D["融合动作"]
  C --> D
  D --> E["仿真步进与采样"]
  E --> F["PPO 更新残差"]
```

## 评测与证据

预印本 §V-A：1,000 环境的 GPU 求解约为论文 CPU 对照的 2.5 倍；CPU 对照是按十核理想并行估算且不计 CPU→GPU 传输。训练因显存限制采用 2,048 个 Isaac Gym 环境，两组数字不是同一项跑分。MIT Humanoid 真机演示使用机载 OSQP 以 100 Hz 求解 MPC，网络输出叠加到名义力矩；100 Hz 不是 GPU 批量吞吐指标。

## 工程实践

复现时分别记录 GPU 批量求解时间、并行环境数量、真实控制周期与策略融合位置。跨地形实验中作者对较高障碍调了 MPC 摆动高度，不宜统一写成完全不改参数。

## 与其他工作对比

这里的残差修正控制器输出，不学习 MPC 代价权重或接触时序；这些方向在结论中列为后续工作。

## 局限与风险

真机实验范围有限；高角速度下的自碰撞等场景未作同等真机验证。残差叠加不是约束满足证明。未核实同论文的完整可运行实现，因此只画算法流程，未画源码时序。

## 结论

这项工作的关键是让 MPC 在强化学习采样中在线运行；仿真训练加速与真机运行频率是两类独立证据。

## 关联页面

- [模型预测控制](../methods/model-predictive-control.md)
- [残差策略学习](../methods/residual-policy-learning.md)

## 参考来源

- [原文、IEEE 元数据和实验视频归档](../../sources/papers/residual-mpc-arxiv-2510-12717.md)

## 推荐继续阅读

- [预印本 §IV：融合位置与训练步骤](https://arxiv.org/html/2510.12717v1#S4)
- [作者实验视频](https://www.youtube.com/watch?v=L2NrPD4yiMs)
