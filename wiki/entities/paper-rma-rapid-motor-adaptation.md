---

type: entity
tags:
  - quadruped
  - reinforcement-learning
  - locomotion
  - sim2real
  - privileged-training
  - online-adaptation
  - berkeley
  - cmu
status: complete
updated: 2026-12-07
original:
  - ../../sources/papers/rma_arxiv_2107_04034.md
arxiv: "2107.04034"
venue: "RSS 2021"
related:
  - ../concepts/privileged-training.md
  - ../concepts/sim2real.md
  - ../concepts/domain-randomization.md
  - ../tasks/locomotion.md
  - ../queries/sim2real-gap-reduction.md
  - ../queries/sim2real-closed-loop-engineering.md
  - ./unitree.md
  - ./extreme-parkour.md
  - ./paper-legged-load-adapt-unknown-dynamic-load.md
  - ../overview/freedof-sim2real-44-papers-technology-map.md
sources:
  - ../../sources/papers/freedof_sim2real_44_catalog.md
  - ../../sources/papers/rma_arxiv_2107_04034.md
  - ../../sources/sites/rma-legged-robots-github-io.md
  - ../../sources/repos/antonilo_rl_locomotion.md
  - ../../sources/blogs/wechat_shenlan_sim2real_sysid_to_adaptation.md
  - ../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md
summary: "RMA（RSS 2021）：特权环境 extrinsics 训练 base policy，历史本体–动作监督训练 adaptation module；A1 异步 10/100 Hz 零微调部署，秒级适应变地形与载荷。"
---

# RMA: Rapid Motor Adaptation for Legged Robots

**RMA**（Kumar et al., [arXiv:2107.04034](https://arxiv.org/abs/2107.04034)，**RSS 2021**）提出 **快速运动自适应**：在仿真中学会 **base policy $\pi$** 与 **adaptation module $\phi$**，部署时仅用 **过去约 0.5 s 的本体–动作历史** 在线估计环境 extrinsics $\hat{z}_t$，使四足在 **变地形、变载荷、磨损** 等场景下 **不到一秒** 调整步态。官方材料：[项目页](https://ashish-kmr.github.io/rma-legged-robots/)、[Raisim 训练代码（antonilo/rl_locomotion）](https://github.com/antonilo/rl_locomotion)。

## 一句话定义

**Phase 1 用特权环境向量 $e_t$ 编码为 $z_t$ 训练 $\pi$；Phase 2 用 on-policy 历史监督训练 $\phi$ 预测 $\hat{z}_t$——部署时 $\phi$@10 Hz + $\pi$@100 Hz 异步运行，无需真机 fine-tuning。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RMA | Rapid Motor Adaptation | 从历史轨迹隐式估计环境 extrinsics 的快速在线自适应 |
| Sim2Real | Simulation to Real | 仿真训练、真机部署的迁移主线 |
| RL | Reinforcement Learning | Phase 1 base policy 用 PPO 等 model-free RL |
| PD | Proportional–Derivative | 策略输出关节位置 setpoint，底层 PD 出力矩 |
| DR | Domain Randomization | 训练随机化质量、摩擦、电机强度等 |
| PPO | Proximal Policy Optimization | 论文采用的 on-policy 策略梯度算法 |
| CMS | Cross-Modal Supervision | ICRA 2023 视觉 locomotion；本仓库代码亦服务该扩展 |

## 为什么重要

- **在线适应范式标杆：** 相对「每换新场景先采 4–8 min 真机数据再优化 latent」（Peng et al.），RMA 用 **单条历史轨迹 <1 s** 即可调整——对低成本四足 **安全探索** 至关重要。
- **特权蒸馏的清晰两阶段：** $e_t$（17 维物理参数）→ $\mu$ 编码 $z_t$（8 维）→ $\pi$；部署时 $\phi$ 直接从 $(x,a)$ 历史回归 $z_t$，**不必辨识完整物理参数**。
- **工程可部署：** **异步双频**（10/100 Hz）适配 A1 级 onboard 算力；**无参考轨迹 / 足端生成器**，仅靠生物力学奖励 + 分形地形即可 sim2real。
- **后续工作母题：** Extreme Parkour 的 ROA、privileged scandots 蒸馏、CMS 视觉扩展等均明确继承 RMA 结构。

## 核心原理
| 模块 | 输入 | 输出 | 训练 |
|------|------|------|------|
| **Encoder $\mu$** | 特权 $e_t$（摩擦、质量、电机强度等） | Extrinsics $z_t\in\mathbb{R}^8$ | 与 $\pi$ **联合 PPO** |
| **Base policy $\pi$** | $x_t$, $a_{t-1}$, $z_t$ | 关节位置 $a_t\in\mathbb{R}^{12}$ | Phase 1 RL |
| **Adaptation $\phi$** | 历史 $x_{t-50:t-1}$, $a_{t-50:t-1}$ | $\hat{z}_t$ | Phase 2 **MSE** + **on-policy** rollout |
| **底层控制** | $a_t$ setpoint | 力矩 | 固定 **PD**（A1 原厂接口） |

### 流程总览

```mermaid
flowchart TB
  subgraph train1["Phase 1 — 特权 RL（仿真）"]
    E["特权环境向量 e_t"]
    MU["Encoder μ"]
    Z["Extrinsics z_t"]
    PI["Base policy π"]
    E --> MU --> Z --> PI
    X1["本体 x_t, 动作 a_{t-1}"] --> PI
    PI --> A["关节位置 a_t"]
  end
  subgraph train2["Phase 2 — 适应模块（仿真监督）"]
    H["历史 x,a（k=50）"]
    PHI["Adaptation φ（1D CNN）"]
    ZHAT["ẑ_t"]
    H --> PHI --> ZHAT
    Z -.->|MSE 目标| ZHAT
  end
  train1 --> train2
  subgraph deploy["部署（真机 A1，零微调）"]
  H2["机载历史 x,a"]
  PHI2["φ @ 10 Hz"]
  Z2["ẑ_t（缓存）"]
  PI2["π @ 100 Hz"]
  PD["PD → 力矩"]
  H2 --> PHI2 --> Z2
  Z2 --> PI2
  X2["x_t, a_{t-1}"] --> PI2
  PI2 --> PD
  end
  train2 --> deploy
```

## 方法要点（提炼）

- **Extrinsics 而非全参数辨识：** $z_t$ 是 $e_t$ 的低维非线性投影；$\hat{z}_t$ 只需让 $\pi$ 输出「正确」动作，**不要求与真值物理参数一一对应**。
- **On-policy 训练 $\phi$：** 若只用「专家」$\pi(z_t{=}\mu(e_t))$ 轨迹，$\phi$ 对部署偏差脆弱；用 **随机初始化 $\phi$** rollout 的 on-policy 数据迭代至收敛（类似 DAgger 精神）。
- **奖励与课程：** 生物力学项（功、触地冲击、足端滑移等）+ 前进速度上限 0.35 m/s；惩罚系数 **课程递增**；地形难度固定随机采样（分形生成器）。
- **与域随机化关系：** DR 覆盖训练分布，**$\phi$ 负责在分布内/边界快速插值**；不同于「一味 DR 换鲁棒性牺牲最优」的纯保守策略。

## 实验与评测（摘要）

| 设定 | 结果要点 |
|------|----------|
| **平台** | Unitree **A1**（12 kg），仿真训练 → **无 fine-tuning** 实机 |
| **OOD 地形** | 岩石、油滑塑料、泡沫床垫、植被、楼梯、沙地等（见[项目页视频](https://ashish-kmr.github.io/rma-legged-robots/)） |
| **消融** | **w/o adaptation** 在变形地面与重载荷下明显劣于完整 RMA；厂商 A1 控制器在 uneven foam 等场景失败 |
| **载荷** | 完整 RMA 可背负至 **~12 kg**（自重同级）；无适应模块约 **8 kg** 即难以前进 |
| **油滑分析** | $\hat{z}$ 前两维在滑移事件时显著变化；**90%** 成功率 |

## 代码与复现

| 资源 | 说明 |
|------|------|
| [antonilo/rl_locomotion](https://github.com/antonilo/rl_locomotion) | **RaiSim** + `raisimGymTorch`；`rsg_a1_task` 环境；~4K iter 训练；亦用于 **CMS（ICRA 2023）** 特权阶段 |
| [vision_locomotion](https://github.com/antonilo/vision_locomotion) | 同作者 **真机视觉** 部署栈（与本文代码分工） |
| Isaac / legged_gym 生态 | 后续 Extreme Parkour 等走 **Isaac Gym** 栈，但 **ROA / 历史估计** 思路同源 |

## 源码运行时序图

官方仓库 [antonilo/rl_locomotion](https://github.com/antonilo/rl_locomotion) 是 RMA 在 RaiSim 上的改版训练栈（服务 CMS 论文，Phase 2 为 DAgger 式历史编码器蒸馏，与原文 RMA 并非逐行一致）。入口命令：`cd raisimGymTorch/env/envs/rsg_a1_task && python runner.py --name random --gpu 1 --exptid 1`（特权策略），再 `cd ../dagger_a1 && python dagger.py --name cms_dagger --exptid 1 --loadpth ../../../../data/rsg_a1_task/EXPT_ID --loadid PRIV_POLICY_ID --gpu 1`（历史编码器蒸馏）。

```mermaid
sequenceDiagram
  autonumber
  participant U as 用户命令行
  participant R as runner.py
  participant V as RaisimGymVecEnv
  participant P as ppo.PPO
  participant D as dagger.py
  participant T as DaggerTrainer
  U->>R: python runner.py --name --gpu --exptid
  R->>V: 读 cfg.yaml 并创建 rsg_a1_task.RaisimGymEnv
  R->>R: 加载 data/base_policy 的 full_22000.pt 与 Steps_Expert 作演示策略
  loop 每次迭代 n_steps
    R->>V: observe 取观测
    R->>P: ppo.observe 采样动作
    R->>V: step 动作 返回 reward 与 dones
    R->>P: ppo.step 存入 storage
  end
  R->>P: ppo.update 按 rl_coeff 混合 PPO 与模仿损失
  R->>R: 保存 full_N.pt 与 policy_N.pt 及 mean var csv
  U->>D: python dagger.py --loadpth --loadid
  D->>T: DaggerExpert 载入 policy_N.pt 冻结 prop_encoder 与 geom_encoder
  loop 每次迭代 n_steps
    D->>T: dagger.observe 由 StateHistoryEncoder 与 MLP 给出学生动作
    D->>V: step 学生动作
    D->>T: dagger.step 存特权观测与专家 latent
  end
  D->>T: dagger.update 对专家 latent 做 MSE 回归
  D->>D: 保存 prop_encoder_N.pt 与 mlp_N.pt
```

图依据：`antonilo/rl_locomotion@f71db81`（2026-12-07 核对），通读了 README、`env/envs/rsg_a1_task/runner.py`、`env/envs/dagger_a1/dagger.py`、`algo/ppo/dagger.py`、`algo/ppo/module.py`（`StateHistoryEncoder`）及 `ppo.py` 的 `rl_coeff` 相关部分，并核对了 `Environment.hpp` 中 `step` 与 `setPdTarget` / `world_->integrate()` 的位置；未安装 RaiSim、未运行训练，真机部署位于另一仓库 `antonilo/vision_locomotion`，未阅读，故图中不画。

## 结论

**RMA 的核心主张是「不必辨识物理参数」：只需回归一个能让策略做对动作的低维 extrinsics，就把 sim2real 适应从分钟级真机采样压到亚秒级历史推断。**

- 起作用的是两阶段特权蒸馏的分工：17 维特权 $e_t$ 经 $\mu$ 压成 8 维 $z_t$ 与 $\pi$ 联合 PPO；$\phi$ 再从约 0.5 s（k=50）本体–动作历史回归 $\hat{z}_t$，且**不要求与真值物理参数一一对应**。
- 最容易被抄错的一步是 $\phi$ 必须 **on-policy** 训练：只用专家 $\pi(\mu(e_t))$ 轨迹会对部署偏差脆弱，需用随机初始化 $\phi$ 的 rollout 迭代到收敛（DAgger 精神）。
- 与域随机化的关系是分工而非替代：DR 负责覆盖训练分布，$\phi$ 负责在分布内/边界快速插值——这正是它不必像纯保守 DR 那样用最优性换鲁棒的原因。
- 适用边界写在实验里：A1 级四足、前进速度上限 0.35 m/s、无参考轨迹与足端生成器；消融显示 w/o adaptation 在变形地面与重载荷下明显更差（完整 RMA 可背 **~12 kg**，无适应约 **8 kg** 即难前进）。
- 工程可部署性来自 **10/100 Hz 异步双频 + 零微调**，适配 onboard 算力；复现走 RaiSim 的 [antonilo/rl_locomotion](https://github.com/antonilo/rl_locomotion)，与后续 Isaac Gym 生态不同栈但同源。
- 作为母题它已被继承：[Extreme Parkour](./extreme-parkour.md) 的 ROA 与深度蒸馏、CMS 的视觉扩展都建立在「历史估计 extrinsics」这一结构上。

## 与其他工作对比

| 工作 | 与 RMA 的差异 |
|------|----------------|
| [Learning to Walk in Minutes](../entities/paper-anymal-walk-minutes-parallel-drl.md) | Teacher–Student **行为克隆**；学生用 proprioception 模仿高度图 teacher |
| Peng et al. 2018 在线 latent 优化 | 需 **数分钟** 真机 rollout；RMA **<1 s** 历史即可 |
| Lee et al. Science Robotics 2020 | 依赖 **预定义轨迹生成器** + 手工领域知识；RMA **无参考轨迹** |
| [Extreme Parkour](./extreme-parkour.md) | **ROA + 深度蒸馏** 扩展 RMA 到 **感知跑酷**；Phase 2 用 DAgger 而非纯 MSE |
| [Legged Load Adapt](./paper-legged-load-adapt-unknown-dynamic-load.md) | 显式 **load characteristics**（质量/摩擦/位姿/速度）+ concurrent estimator；焦点是箱载动态载荷而非通用环境 extrinsics |

## 参考来源

- [RMA 论文 ingest 档案](../../sources/papers/rma_arxiv_2107_04034.md)
- [RMA 项目页归档](../../sources/sites/rma-legged-robots-github-io.md)
- [antonilo/rl_locomotion 代码归档](../../sources/repos/antonilo_rl_locomotion.md)
- Kumar et al., *RMA: Rapid Motor Adaptation for Legged Robots*, RSS 2021 — [arXiv:2107.04034](https://arxiv.org/abs/2107.04034)

## 工程实践

- **异步双频部署接口：** 底层基础策略运行在 **100 Hz** 以响应快变接地冲击，1D-CNN 适应模块在异步 **10 Hz** 滑窗推断 8 维环境外在隐向量 $z_t$，兼顾计算延迟与在线辨识稳定性。
- **课程式动作噪音与地形：** Phase 1 使用特权物理参数先建立可行步态，Phase 2 用线性回归或平滑监督损失蒸馏至纯本体历史，需确保监督数据包含跌倒恢复边缘状态。

## 常见误区或局限

- **误将 $z_t$ 等价为可解释物理参数：** 适应向量是面向控制性能的紧凑潜表示，未必一一对应真实地面摩擦或质量。
- **极快突变冲击的滞后：** 10 Hz 滑动窗口适应需要约数步接触后才能收敛到新工况，对突如其来的空中绊倒仍依赖底层策略的默认鲁棒性。

## 关联页面

- [Imitation Learning (IL, 模仿学习)](../methods/imitation-learning.md) — 历史观测到 extrinsics 的监督训练需覆盖部署偏差；低维隐变量不要求对应全套物理参数。

- [Privileged Training](../concepts/privileged-training.md) — RMA 是特权训练 + 适应模块的经典实例
- [Sim2Real](../concepts/sim2real.md) — 在线适应缩小动力学与地形 gap
- [Locomotion](../tasks/locomotion.md) — 四足盲走 / 自适应行走任务谱系
- [Sim2Real gap 缩小 query](../queries/sim2real-gap-reduction.md) — RMA 列为在线适应路线
- [Sim2Real 闭环误差分层工程](../queries/sim2real-closed-loop-engineering.md) — 时变工况段用 RMA 接力 SysID/前馈
- [Extreme Parkour](./extreme-parkour.md) — RMA 式历史估计用于跑酷 Teacher
- [Legged Load Adapt](./paper-legged-load-adapt-unknown-dynamic-load.md) — 箱载动态载荷特征估计的四足扩展
- [Unitree](./unitree.md) — A1 硬件平台

## 推荐继续阅读

- [RMA 方法视频](https://youtu.be/qKF6dr_S-wQ)
- [CMS：Learning Visual Locomotion with Cross-Modal Supervision](https://antonilo.github.io/vision_locomotion/) — RMA 代码栈上的视觉扩展
- Fu et al., *Coupling Vision and Proprioception for Navigation of Legged Robots* — 同组视觉 + 本体导航
