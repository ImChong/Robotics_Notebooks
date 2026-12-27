---
type: entity
project_id: difftau
arxiv: "2612.40433"
project: https://difftau.github.io/
tags: [paper, differentiable-simulation, reinforcement-learning, locomotion, contact-dynamics, zju]
status: complete
updated: 2026-12-27
summary: "DiffTau 将硬接触事件时间作为可微量，通过 saltation 矩阵的等价自动微分在同一短视界反传中生成 actor 梯度和 critic 状态导数监督。"
original:
  - ../../sources/papers/difftau-arxiv-2612-40433.md
sources:
  - ../../sources/papers/difftau-arxiv-2612-40433.md
  - ../../sources/sites/difftau-project.md
related:
  - ../concepts/differentiable-simulation.md
  - ../methods/actor-critic.md
  - ../methods/reinforcement-learning.md
  - ./paper-shac.md
---

# DiffTau：通过硬接触事件梯度训练 Actor 和 Critic

## 一句话定义

在事件驱动的硬接触仿真中，不只对碰撞冲量求导，还对碰撞、滑转粘等事件的发生时刻求导，并将同一次反传得到的状态导数用于 critic 训练。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| DiffTau | Differentiable Tau | 可微接触事件时刻 |
| SHAC | Short-Horizon Actor-Critic | 短视界可微仿真反传加价值尾项 |
| RK4 | Fourth-Order Runge–Kutta | 模式内四阶积分 |
| TD | Temporal Difference | 价值函数时间差分训练 |
| IQM | Interquartile Mean | 去掉两侧四分之一后聚合均值 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Xiaoyong Zhang、Xiyan Liu、Guoyong Mao |
| 机构 | 浙江大学（Zhejiang University） |
| 论文 | [arXiv v1](https://arxiv.org/abs/2612.40433v1)，2026-12-24 |
| 测试对象 | 平面 HalfCheetah，9 点硬接触；自建 JAX 仿真 |
| 开放状态 | 项目页可读；截至 2026-12-27 未发现作者公开训练代码或 checkpoint |

## 为什么重要

固定步长仿真即使把前向轨迹积分得很准确，若小扰动未改变撞地步数，自动微分仍可能遗漏“何时触地”的影响；梯度与物理效果不是一回事。只拟合 critic 标量价值，也不保证其在当前状态附近的变化方向正确。对依赖短视界仿真反向传播的强化学习，这两处都会影响优化方向。

## 核心原理与流程总览

状态 x=(q,v,u,z) 中 u 在每个控制周期恒定、z 是奖励积分。事件由 guard g(x)=0 触发，模式向量场从 F⁻ 切换到 F⁺，状态经 reset R 更新。对横截事件，状态变化引起事件时刻变化，saltation 修正（式 3）为 Ξ=D_xR+(F⁺−D_xR F⁻)D_xg/(D_xg F⁻)，反向用 Ξ 转置；固定 τ 只留下第一项。触地时速度/接触力不连续；滑转粘时速度连续但摩擦力跳变，不能只关注撞地；粘转滑在静动摩擦系数不等时引入力跃变；离地力趋零，理想连续流无需该修正。固定控制时刻也不需事件时间修正。

```mermaid
flowchart TD
  A["批环境: actor 采样动作"] --> B["RK4 试子步并检查 guard"]
  B --> C{"事件跨越?"}
  C -->|否| D["接受子步"]
  C -->|是| E["压紧事件环境; 求 guard 首根"]
  E --> F["reset 与新接触模式"]
  D --> G["记录决策与事件 tape"]
  F --> G
  G --> H["H 步 / 窗口末目标 critic"]
  H --> I["固定长度反向重放; 恢复隐式事件时刻导数"]
  I --> J["policy gradient 更新 actor"]
  I --> K["状态伴随作为梯度监督"]
  K --> L["critic: TD 值 + 归一化导数误差"]
  L --> H
```

- **事件定位**：各环境独立时钟，缓冲容量不足则延后服务；Illinois regula falsi 加二分保护求根，时间 bracket 小于 10⁻¹⁴ s。反向从 tape 恢复已选分支，不重复搜根。
- **隐式微分**：式 (7) 令前向 τ 不变，反向引入 guard 的隐式导数；事件前后两段流共享同一 τ，自动微分复现 Ξ，无需显式构造。
- **Actor + critic**：短窗口奖励与目标价值尾项对策略反传；各状态伴随同时监督 critic。损失为按目标方差归一化的 TD 标量误差与按平均靶范数平方归一化的梯度误差加权和（式 13），不增加 rollout，但需 critic 二次微分。

## 实验与评测

论文 §V 采用同一个硬接触模拟器、各方法独立调参、每方法 16 个新训练种子；最终在 100 个固定初始状态下评估确定性动作，汇报 IQM 与 95% bootstrap CI。一个 sample 是一个环境的单控制步。各方法均仅训练一百万 samples。

| 方法 | 最终回报 IQM（95% CI） | 达 PPO 最终回报样本数 | 完整训练耗时 |
|---|---:|---:|---:|
| PPO | 6283 [6053,6547] | 1000k | 38.5 min |
| SAC | 7478 [7237,7688] | 159k | 81.9 min |
| SHAC（固定 τ） | 5504 [4906,6135] | 未达 | 75.1 min |
| DiffTau | 8114 [8093,8118] | 82k | 93.3 min |

同样终值的时间才可比：DiffTau 到 PPO 终值约 13.5 min，为全 PPO run 35%，不是完整百万步训练快12倍。到 SAC 终值需 279k samples、31.7 min。每 run 四 CPU 核（双 AMD EPYC 9455 主机）。

- 同摩擦系数、16 步窗口的中心差分方向导数中位误差 ≤5.8×10⁻⁸（全部事件）；固定 τ 时 99% 窗口误差 >1%，33% 反号；仅触地仍 99%，进一步包括滑转粘降至 4.3%。
- 静摩擦=1.2 倍动摩擦测试（不重训）中，只求触地与滑转粘时间仍有 85% 窗口误差 >1%。不可混入训练摩擦系数。
- 同配置下无 critic 导数监督的 all-event 达 PPO 终值需 342k，加入后为 82k（约4.2倍样本节省）；最终 IQM 从 7939 到 8114，CI 收窄。

## 结论

**硬接触事件的时间导数是短视界梯度方法能否充分利用接触动力学的关键，价值预测准确不等于价值梯度准确。**

1. 验证前向状态之外，须用事件序列不变的中心差分检查反向方向。
2. 接触切换不必有速度跃变，摩擦力跳变也可使梯度失真。
3. 同一次反传可生成 critic 导数靶，但需考虑二次微分与裁剪的成本。
4. 对比样本效率时同时给出同目标墙钟时间，不能把样本节约当总体加速。
5. 证据仅平面点接触仿真，不能推断 G1 面接触控制或真机收益。

## 与其他工作对比

[SHAC](./paper-shac.md) 以短视界反传加标量价值 bootstrap 获得策略梯度；DiffTau 保留训练骨架，但使用事件时间导数并训练 critic 的状态导数。PPO 和 SAC 不要求模拟器梯度，是同前向模型的对照，不是移除 DiffTau 模块的消融。

## 工程实践

Table III 的 DiffTau 配置：8 并行环境、60 Hz 控制、16 RK4 子步约1 ms、H=16；两个独立 400/200/100 ELU 层 MLP + layer norm，actor/critic LR 分别 5.9e-4/4.1e-4，γ=.981、TD λ=.965、ρ=10、梯度靶权重 β=.69。测试事件求根时应分别报告事件数、根误差、参考有限差分收敛检验与时间；若训练出现事件分支切换，不能直接声称梯度仍精确。

**源码运行时序图不适用**：项目页仅展示与结果，未发布可运行训练入口。上图来自论文算法，不对应已核验源码调用。未运行作者模拟器或策略。

## 局限与风险

- 只对轨迹已发生的接触事件求导，不给未发生事件提供方向；guard 掠切、事件顺序改变及复杂约束的可微性不能由本实验保证。
- 10⁻¹⁴ s 是根搜索时间 bracket，不是仿真时钟实测准确性或真机控制延时。
- 没有三维、面接触、人形及硬件部署验证；只在自建模拟器中远离接触及限位的加速度与 MuJoCo 相符。仿真梯度计算不代表硬件可直接用。
- 完整实现、检查点未发现；数据未独立复现。

## 关联页面

- [纵深学习路线](../../roadmap/depth-rl-locomotion.md)

- [可微仿真](../concepts/differentiable-simulation.md) — 接触混合动力学导数。
- [Actor–Critic](../methods/actor-critic.md) — 价值函数与策略梯度接口。
- [强化学习](../methods/reinforcement-learning.md) — 一阶与黑箱策略训练。
- [SHAC](./paper-shac.md) — 短视界训练的直接算法背景。

## 参考来源

- [论文原文归档](../../sources/papers/difftau-arxiv-2612-40433.md)
- [项目页核查](../../sources/sites/difftau-project.md)

## 推荐继续阅读

- [DiffTau arXiv v1 全文](https://arxiv.org/html/2612.40433v1)
- [SHAC 原文](https://arxiv.org/abs/2204.07137)
