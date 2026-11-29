---
type: method
tags: [control, optimization, reinforcement-learning, model-based-rl, mpc]
status: complete
updated: 2026-11-30
related:
  - ../tasks/autonomous-car-racing.md
  - ../concepts/autonomous-drifting-control.md
  - ../comparisons/grip-racing-vs-drifting-control.md
  - ./model-based-rl.md
  - ./model-predictive-control.md
  - ../formalizations/variational-objective.md
  - ../entities/paper-pgif-mppi.md
  - ../entities/paper-offroad-global-nav.md
  - ../entities/paper-racer-residual-adaptive-wheeled-quadruped-racing.md
  - ../../roadmap/depth-car-racing.md
sources:
  - ../../sources/papers/williams_2018_mppi_autorally.md
  - ../../sources/papers/optimal_control.md
  - ../../sources/papers/pgif_mppi_arxiv_2608_08323.md
  - ../../sources/papers/offroad_global_nav_arxiv_2607_23743.md
original:
  - ../../sources/papers/williams_2018_mppi_autorally.md
summary: "模型预测路径积分（MPPI）是一种基于样本的概率模型预测控制方法，通过海量并行轨迹采样与加权平均，实现了对非凸、非平滑动力学系统的高效控制。"
---

# Model Predictive Path Integral (MPPI)

**MPPI（信息论模型预测路径积分控制）** 是一种基于采样（Sampling-based）的随机最优控制算法。它不依赖于对动力学方程进行求导（与 DDP/iLQR 不同），而是通过在 GPU 上并行生成成千上万条随机轨迹，并依据 KL 散度最小化导出的自由能重要性采样加权聚合来计算最优动作。

## 一句话定义

> 放弃动力学求导与 QP 线性化，用 GPU 上数千条并行前向 rollout 的指数加权平均在毫秒内近似最优控制序列，使非光滑代价、松散泥地滑动过弯（AutoRally 漂移）与可微/神经网络前向模型同台闭环。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| IT-MPC / MPPI | Information-Theoretic MPC / MPPI | 基于自由能下界与 KL 散度的信息论路径积分控制 |
| iLQR | iterative Linear Quadratic Regulator | 对非线性系统迭代线性化求解的轨迹优化方法 |
| GPU | Graphics Processing Unit | 图形处理器，大规模并行前向轨迹 Rollout 加速核心 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| MPC | Model Predictive Control | 滚动时域内优化控制序列的预测控制 |

## 为什么重要

- **非微分与极端滑动友好**：可以直接优化撞墙硬指示代价、越野高摩擦突变及非光滑神经网络动力学（如 AutoRally 1:5 赛车 **>1700 圈 / >100 km** 泥地高速大侧滑实跑，见 [T-RO 2018 归档](../../sources/papers/williams_2018_mppi_autorally.md)）。
- **天然并行**：极其适配 NVIDIA CUDA 并行前向预测，可以在 ~25 ms 预算内（40 Hz 闭环）完成数千次 2 秒时域推演。
- **鲁棒性强**：在可穿过多峰局部极小的自主竞速/漂移与越野避障环境中比单步局部梯度更不易陷死。

## 核心原理

### 主要技术路线

MPPI 的核心是基于信息论（自由能下界与受控/先验轨迹分布 KL 散度极小化）的路径积分控制律（详见 [AI 竞速赛车纵深路线](../../roadmap/depth-car-racing.md) Stage 4）：

```mermaid
flowchart LR
  U0["当前名义动作序列"] -->|"注入高斯噪声 (GPU 并行采样)"| S["K 条随机动作轨迹 u^(k)"]
  S --> R["动力学前向 rollout (NN 或物理模型) -> 累计代价 S(tau_k)"]
  R --> W["Softmax 指数权重<br/>w_k = exp(-S(tau_k)/lambda)"]
  W --> AVG["加权平均更新 -> Savitzky-Golay 平滑滤波 -> 执行首步 u_0*"]
  AVG -->|"下个控制周期滚动移位"| U0
```

1. **随机采样**：在当前动作序列上叠加高斯噪声，生成大量备选动作序列。
2. **前向仿真 (Rollout)**：在模型（25 维物理基函数或 AutoRally 2×32 `tanh` 神经网络、甚至叠加残差模型如 [RACER](../entities/paper-racer-residual-adaptive-wheeled-quadruped-racing.md)）中并行推演这些序列，计算每条路径的累计代价 $S(\tau)$。
3. **指数加权平均**：使用 Softmax 形式的权重聚合动作：
   $$ u_t^* = \frac{\sum \exp(-\frac{1}{\lambda} S(\tau)) u_t(\tau)}{\sum \exp(-\frac{1}{\lambda} S(\tau))} $$
   其中 $\lambda$ 是逆温度参数，控制对低代价轨迹的聚焦程度。
4. **滤波平滑与滚动优化**：按 AutoRally 实车实践施加 Savitzky-Golay 局部多项式滤波抑制采样抖振后仅执行首个动作，然后进入下一控制周期。

社交导航里若把行人写成当前点障碍，会在交叉场景里低估风险。[PGIF-MPPI](../entities/paper-pgif-mppi.md) 把运动学预测铺成沿速度方向拉长的各向异性高斯场，300 走廊场景碰撞率 0%，Hard 密度则以超时换安全。越野长程里 MPPI 常作为 **短程执行器**：[Off-Road Global Nav](../entities/paper-offroad-global-nav.md) 用学习 costmap + A\* 出路点，Warthog 上再以 TerrainNet 局部图跑 MPPI。

## 工程实践

- **必加控制平滑与防甩尾稳定代价：** 无平滑直接输出采样平均值极易在舵机上高频颤振，应像 AutoRally T-RO 2018 那样对序列加 Savitzky-Golay 滤波；高速漂移/越野转弯时在代价里显式加侧倾稳定边界（例如 AutoRally 对稳定滑移角 \(|\zeta| \le 0.75\,\text{rad}\) 的安全护栏）防止 High-side 翻车。
- **温度 \(\lambda\) 与采样方差 \(\Sigma\) 需按归一化代价比例共调：** 当赛道切换至急弯或低附着冰面导致多数轨迹代价暴涨时，过小的 \(\lambda\) 会退化成仅由一条极幸运噪声主导（样本退化），导致下一帧大幅震荡；需配合自归一化权重与自适应采样方差。

## 局限与风险

- **无强约束硬可行性保证：** 与梯度 SQP / MPCC 不同，MPPI 默认通过大罚项吸收边界约束，少数极端场景若全部采样轨迹均穿墙则找不到无碰可行均值（须配合轨迹 fallback 或 [CBF](../concepts/control-barrier-function.md) 安全滤子）。
- **高维状态采样复杂度爆炸：** 当动作空间超过十余维（如全尺寸人形或高度敏捷灵巧手）且未加梯度指导/隐空间压缩时，有限粒子数难以覆盖有效流形。

## 关联页面
- [自主赛车竞速（任务页）](../tasks/autonomous-car-racing.md) — MPPI 在松散路面、AutoRally 漂移与轮足过弯中的核心位置
- [自主漂移控制](../concepts/autonomous-drifting-control.md) — 与 MARTY / NMPC / SAC 的横向对比
- [抓地竞速 vs 漂移控制](../comparisons/grip-racing-vs-drifting-control.md)
- [Model-Based RL](./model-based-rl.md)
- [Model Predictive Control (MPC)](./model-predictive-control.md)
- [变分目标函数](../formalizations/variational-objective.md)
- [RACER（轮足竞速 MPPI + LoRRA 残差）](../entities/paper-racer-residual-adaptive-wheeled-quadruped-racing.md)
- [PGIF-MPPI](../entities/paper-pgif-mppi.md) — 行人预测高斯场；JAX 仓已开源
- [Off-Road Global Nav](../entities/paper-offroad-global-nav.md) — 越野 LRP 路点的 MPPI 短程执行（Phoenix / TerrainNet）

## 参考来源
- [williams_2018_mppi_autorally.md](../../sources/papers/williams_2018_mppi_autorally.md) — Williams et al., *Information-theoretic model predictive control: Theory and applications to autonomous driving* (IEEE T-RO 2018)
- [optimal_control.md](../../sources/papers/optimal_control.md)
- [PGIF-MPPI 论文摘录](../../sources/papers/pgif_mppi_arxiv_2608_08323.md)
- [Off-Road Global Nav 论文摘录](../../sources/papers/offroad_global_nav_arxiv_2607_23743.md)

## 推荐继续阅读

- [AI 竞速赛车纵深路线（depth-car-racing）Stage 4](../../roadmap/depth-car-racing.md)
- [RACER 论文（arXiv:2610.07409）：用残差模型修正低层跟踪闭环给 MPPI 带来的失配](../entities/paper-racer-residual-adaptive-wheeled-quadruped-racing.md)
