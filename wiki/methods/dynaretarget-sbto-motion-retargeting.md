---
type: method
tags: [robotics, motion-retargeting, humanoid, loco-manipulation, trajectory-optimization, sampling-based-optimization, imitation-learning, contact-rich-manipulation]
status: complete
date: 2026-06-17
updated: 2026-12-26
related:
  - ../entities/paper-ppato.md
  - ../concepts/motion-retargeting.md
  - ../concepts/motion-retargeting-pipeline.md
  - ./spider-physics-informed-dexterous-retargeting.md
  - ./motion-retargeting-gmr.md
  - ./dsms-contact-implicit-multiple-shooting.md
  - ../entities/sbto.md
  - ../entities/paper-hrl-stack-03-omniretarget.md
  - ../entities/paper-notebook-dynaretarget-dynamically-feasible-retargeting-us.md
  - ../entities/paper-shooting-for-contact.md
  - ../tasks/loco-manipulation.md
  - ./imitation-learning.md
sources:
  - ../../sources/papers/dynaretarget_arxiv_2602_06827.md
  - ../../sources/sites/dynaretarget-github-io.md
  - ../../sources/repos/sbto.md
original: ../../sources/papers/dynaretarget_arxiv_2602_06827.md
summary: "DynaRetarget 用增量时域 SBTO（CEM + MuJoCo rollout）把 IK 运动学参考 refinement 为长时域动力学可行的人形–物体轨迹，再训 PPO 跟踪策略零样本上真机；相对 SBMPC（SPIDER）在 OmniRetarget 285 条 motion 上成功率约翻倍。"
---

# DynaRetarget / SBTO（增量采样式动力学重定向）

## 一句话定义

**DynaRetarget**（Dhédin 等，arXiv:[2602.06827](https://arxiv.org/abs/2602.06827)，[项目页](https://atarilab.github.io/dynaretarget.io/)）是一条面向 **人形 loco-manipulation** 的完整重定向管线：先用 **IK** 得到运动学参考，再用 novel **SBTO**（Sampling-Based Trajectory Optimization）把 imperfect kinematic 轨迹精炼为 **动力学可行** 状态序列，最后以 **PPO + domain randomization** 学习 tracking policy 并 **零样本** 部署真机。核心算法 **SBTO** 开源于 [Atarilab/sbto](https://github.com/Atarilab/sbto)（wiki 实体页：[sbto](../entities/sbto.md)）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SBTO | Sampling-Based Trajectory Optimization | 增量扩展优化时域的采样式轨迹优化（本文核心） |
| SBMPC | Sampling-Based Model Predictive Control | 短视距 receding-horizon 采样 MPC；SPIDER 等基线 |
| CEM | Cross-Entropy Method | SBTO 默认采样分布更新器 |
| FHTO | Fixed-Horizon Trajectory Optimization | SBTO 内环固定窗口子问题 |
| IK | Inverse Kinematics | 运动学前端，产出 imperfect 参考 |
| DR | Domain Randomization | RL 训练随机化以 sim2real |
| G1 | Unitree G1 Humanoid | 论文主实验平台 |

## 为什么重要

- **长时域 loco-manipulation 的 dynamic gap：** 纯 IK（PHC/GMR）与 kinematic-only 数据集（如 [OmniRetarget](../entities/paper-hrl-stack-03-omniretarget.md) 初版轨迹）常缺真实接触、脚滑与穿透；下游 RL 会把伪影当监督放大。
- **相对 SBMPC 的算法差异：** [SPIDER](./spider-physics-informed-dexterous-retargeting.md) 等用 **短 horizon MPC** 做 refinement，论文指出其 **短视、贪心不可回溯、轨迹抖动** 三问题；SBTO 通过 **incremental horizon + warm-start** 在保持采样优化框架的同时逼近 **full-horizon** 一致性。
- **可规模化 synthetic 数据：** 在 OmniRetarget **285** 条 G1–box motion 上 SBTO_skip 成功率 **76.8%** vs SPIDER **37.9%**；精炼轨迹使下游 RL 成功率 **97%** vs kinematic 参考 **79%**（Table V），并支持 **物体质量/尺寸/几何** 增广而无需新人类演示。

## 核心原理

### 主要技术路线

| 阶段 | 输入 / 输出 | 作用 |
|------|-------------|------|
| **IK 重定向** | 人–物体演示 | 运动学可行 robot–object 参考（可来自 OmniRetarget 等） |
| **SBTO refinement** | kinematic 参考 + MuJoCo 模型 | CEM 采样 **PD 目标 knot**，partial rollout 最小化 tracking + 碰撞代价 |
| **增量时域** | knot 序列 $\boldsymbol{\tau}$ | 外环增加决策变量；内环 FHTO 至 $\sigma_{\min}$；**SBTO_skip** 缓存已收敛前缀 |
| **RL tracking** | SBTO 轨迹 + 仿真 contact | PPO（mjlab）+ object/body tracking + contact match + DR |
| **Sim2Real** | 训练策略 | 真机零样本 loco-manipulation（踢、搬、推、手递等） |

## 管线总览（Mermaid）

```mermaid
flowchart LR
  subgraph in["输入"]
    H[人–物体演示]
  end

  subgraph kin["Step 1：IK 重定向"]
    IK[运动学 robot–object 参考<br/>可有缺失接触/穿透]
  end

  subgraph sbto["Step 2：SBTO 动态精炼"]
    INC[增量扩展优化时域<br/>CEM + MuJoCo rollout]
    SKIP[SBTO_skip 前缀缓存]
    INC --> SKIP
  end

  subgraph rl["Step 3：RL 跟踪"]
    PPO[PPO + residual action<br/>contact match reward]
    DR[物体/摩擦/推力 DR]
    PPO --> DR
  end

  subgraph out["输出"]
    SIM[仿真 tracking 策略]
    REAL[真机零样本 loco-manipulation]
  end

  H --> IK
  IK --> INC
  SKIP --> PPO
  DR --> SIM
  SIM --> REAL
```

## SBTO vs SBMPC（相对 SPIDER）

| 维度 | SBMPC（SPIDER 等） | SBTO（DynaRetarget） |
|------|-------------------|----------------------|
| 优化视野 | 短 horizon，每步 receding | 增量增长至 **full horizon**；effective horizon 可达数秒 |
| 早期决策 | 执行后难回溯 | 长 effective horizon 内持续 refine 早期 knot |
| 轨迹形态 | 反馈控制易 **抖动** | 开环控制序列，smoothness 优于 SPIDER（Table III） |
| OmniRetarget 285 motions | **37.9%** success | **76.8%**（SBTO_skip） |

成功判据：物体平均位置误差 <10 cm 且旋转误差 <25°。论文的有效视距分析中，某案例 SBTO 的有效视距约 **3.4 s**（SPIDER 固定视距 1.2 s），主要由 $\sigma_{\min}$ 决定；直接在全时域上一次性优化（不做增量）在测试案例上系统性失败。

## 源码运行时序图

官方入口为 `python3 sbto/main.py solver=cem task.cfg_ref.motion_path=datasets/robot-object/sub10_largebox_000_original.npz`（Hydra 默认 `warm_start=incremental`，即增量时域 SBTO）。

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户 CLI
    participant M as sbto/main.py
    participant H as utils/hydra.py
    participant T as TaskMjRef 与 ReferenceMotion
    participant O as run/optimize.py
    participant S as CEM 求解器
    participant R as SimMjRollout
    participant D as data/save.py

    U->>M: 运行 main.py 并传入 Hydra 覆盖参数
    M->>H: instantiate_from_cfg 实例化 sim task solver
    H->>T: 构造任务并由 ReferenceMotion 读取 OmniRetarget npz 的 qpos 与 fps
    M->>H: get_warm_start_state_solver 用参考关节角反缩放得到 PD knot 初值
    M->>H: optimize_and_save_data 按 warm_start 选择 optimize_incremental_opt
    loop 逐步增加参与优化的 knot 数 N_knots_to_opt
        loop 直到协方差对角最大值低于 min_std_next 或达到 N_max_incr
            O->>S: get_samples 采样 PD 目标 knot
            O->>R: rollout_t_steps 插值后调用 mujoco.rollout 并行仿真到 t_end
            R-->>O: 返回状态轨迹与 sensordata 观测
            O->>T: task.cost 计算跟踪与接触等代价
            O->>S: update 取精英样本更新均值与协方差
        end
    end
    O-->>D: 返回最终求解器状态与最优样本
    D-->>U: save_results 重放最优 knot 并写出 best_trajectory.npz 与配置
```

图依据：`Atarilab/sbto@cbed4ed`（2026-12-07 核对），通读了 `README.md`、`sbto/main.py`、`sbto/utils/hydra.py`、`sbto/run/optimize.py`、`sbto/solvers/{solver_base,cem}.py`、`sbto/sim/{sim_base,sim_mj_rollout}.py`、`sbto/tasks/{task_mj_ref,g1/robot_object_ref}.py`、`sbto/utils/extract_ref.py`、`sbto/data/save.py` 与 `conf/config.yaml`；未下载 OmniRetarget 数据集、未实际运行。`SimMjRollout._update_steps_to_skip` 通过 `first_divergence_index_numba` 跳过各样本共享的控制前缀，对应前缀缓存（SBTO_skip）。仓库只含 SBTO 优化器，不含 IK 前端、PPO 训练与真机部署。

## 工程实践

- **优化器部署**：[Atarilab/sbto](https://github.com/Atarilab/sbto) 提供 Hydra 配置化的 SBTO 优化器，可直接对接 MuJoCo 模型。
- **前缀缓存加速**：启用 `SBTO_skip` 缓存已收敛前缀，可在保持成功率的同时将仿真步数降至接近单次 MPC 量级。

## 局限与阅读时注意点

- **计算：** 全 SBTO 约为 SPIDER 的 **3.3×** 仿真步；SBTO_skip 约 **0.96×** 且成功率更高，但绝对成本仍高（论文约 **20 s CPU / 1 s**  motion，112-core Xeon）。
- **参考质量下界：** 手–物体接触突变或物体朝向翻转时仍易失败。
- **开源范围：** [sbto](https://github.com/Atarilab/sbto) 发布 **SBTO 优化器**；IK 前端与 RL/mjlab 训练以论文描述为准，需自行对接 OmniRetarget 等上游。
- **RL 训练栈：** 论文使用 **mjlab**（GPU MuJoCo）；与 holosoma/Isaac 栈的复现需自行对齐观测与 reward。

## 关联页面

- [Motion Retargeting（动作重定向）](../concepts/motion-retargeting.md) — 「运动学 vs 动力学」分层。
- [Motion Retargeting Pipeline（动作重定向流水线）](../concepts/motion-retargeting-pipeline.md) — 本方法占据「IK → 物理修补」段的 **增量 SBTO** 落点。
- [SPIDER（物理感知采样式灵巧重定向）](./spider-physics-informed-dexterous-retargeting.md) — 同族采样物理 refinement，**SBMPC** 对照基线。
- [sbto（SBTO 官方实现）](../entities/sbto.md) — 仓库结构与 Hydra 用法
- [OmniRetarget](../entities/paper-hrl-stack-03-omniretarget.md) — 默认 kinematic 参考数据源与对比 baseline。
- [Loco-Manipulation（移动操作）](../tasks/loco-manipulation.md) — 任务域。
- [DynaRetarget vs TopoRetarget（接触保真重定向对比）](../comparisons/dynaretarget-vs-toporetarget-retargeting.md) — 动力学层 vs 运动学层接触保真选型对比。
- [DSMS / Shooting for Contact](./dsms-contact-implicit-multiple-shooting.md) — 接触隐式 **IPOPT 多重打靶** 动力学精炼对照（任意硬约束更强；论文 Table II 与 SBTO 同档落地率）。

## 推荐继续阅读

- arXiv：<https://arxiv.org/abs/2602.06827>
- 项目页：<https://atarilab.github.io/dynaretarget.io/>
- SBTO 代码：<https://github.com/Atarilab/sbto>
- OmniRetarget 数据：<https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset>
- Shooting for Contact（DSMS）：<https://shooting-for-contact.github.io/>

## 参考来源

- [dynaretarget_arxiv_2602_06827.md](../../sources/papers/dynaretarget_arxiv_2602_06827.md) — 论文全文消化（主归档）
- [dynaretarget-github-io.md](../../sources/sites/dynaretarget-github-io.md) — 项目页
- [sbto.md](../../sources/repos/sbto.md) — SBTO 官方实现

- [PPATO](../entities/paper-ppato.md)：将冻结跟踪策略放进每个 CEM rollout，只优化接触相关 residual，作用于离线物理精修；论文关键参数附录尚缺。
