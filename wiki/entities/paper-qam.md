---
type: entity
project_id: qam-q-learning-adjoint-matching
tags: [paper, rl, flow-matching, offline-rl, action-chunking, manipulation, berkeley]
status: complete
updated: 2026-12-28
arxiv: "2601.14234"
venue: ICLR 2026
project: https://colinqiyangli.github.io/qam
code: https://github.com/ColinQiyangLi/qam
original: ../../sources/papers/qam_arxiv_2601_14234.md
sources:
  - ../../sources/papers/qam_arxiv_2601_14234.md
  - ../../sources/sites/qam.md
  - ../../sources/repos/qam.md
  - ../../sources/blogs/wechat_tju_rl_lab_flow_policy_optimal_control_2026-12-14.md
related:
  - ./paper-adjoint-matching.md
  - ./paper-flow-matching-generative-modeling.md
  - ./paper-sfedit-flow-policy-optimization.md
  - ./paper-otql-flow-policy-steering.md
  - ./paper-lwd-fleet-scale-rl.md
  - ../concepts/flow-matching-embodied-policy.md
  - ../methods/reinforcement-learning.md
  - ../methods/action-chunking.md
  - ../methods/diffusion-policy.md
  - ../queries/flow-policy-optimal-control-map.md
summary: "QAM（ICLR 2026）将 Adjoint Matching 引入连续动作 TD 学习，把 critic 动作梯度转化为无须穿过受控流策略 BPTT 的逐步回归损失；OGBench 50 任务离线 RL 均分达 44（QAM-F 45、QAM-E 46），并已开源 MIT JAX 实现。"
---

# QAM：Q-learning with Adjoint Matching（ICLR 2026）

| 项 | 内容 |
|---|---|
| 作者 | Qiyang Li, Sergey Levine |
| 机构 | 加州大学伯克利分校（UC Berkeley） |
| 会议 / 版本 | ICLR 2026 · [arXiv:2601.14234v4](https://arxiv.org/abs/2601.14234)（2026-05-18；v1: 2026-01-20） |
| 开源状态 | **已开源** — [`ColinQiyangLi/qam`](https://github.com/ColinQiyangLi/qam)（MIT，JAX/Flax，含 `exp_data/`）。另：PyTorch 移植 [`RLinf/RLinf#1811`](https://github.com/RLinf/RLinf/pull/1811) 截至 2026-12-28 仍为 **open（未合并）** |

## 一句话定义

**QAM 把 Adjoint Matching 引入连续动作时序差分（TD）学习：以行为流策略构造参考漂移、以 critic 终点动作梯度 `-τ∇_{a_1} Q(s, a_1)` 初始化精简伴随，在不穿过受控多步流策略做 BPTT 的前提下，保留多步表达力并收敛到行为正则最优策略 `π*(a|s) ∝ π_β(a|s) exp(τ Q(s,a))`。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| QAM | Q-learning with Adjoint Matching | 本文算法：结合精简伴随与 TD 学习的流策略抽取 |
| AM | Adjoint Matching | 来自 Domingo-Enrich 等（ICLR 2025）的精简伴随回归方法 |
| BAM | Basic Adjoint Matching | 保留受控模型 Jacobian 的消融基线（等价于 SDE BPTT） |
| FQL | Flow Q-Learning | 将多步流蒸馏成单步噪声条件策略的基线；亦用于 `QAM-FQL` 变体 |
| TD | Temporal Difference | 时序差分，用于训练 critic 集成（K=10 悲观自举） |
| VJP | Vector–Jacobian Product | 沿行为流参考漂移反向递推精简伴随的算子 |
| OGBench | Offline Goal-Conditioned RL Benchmark | 本文评测使用的 10 域 50 任务长程稀疏奖励基准 |

## 为什么重要

- **打破表达力与可优化性的两难**：只用价值不用梯度（FAWAC）学习效率低（OGBench 均分仅 8）；直接对多步去噪做 BPTT（FBRAC）数值不稳定（均分 11）；单步蒸馏（FQL）虽稳但损失多步表达力（均分 36）。
- **无需噪声动作上的 Critic 梯度**：相比分类器引导类方法（CGQL / QSM）依赖分布外带噪中间动作处的 `∇Q`，QAM 仅在无噪终点动作 `a_1` 计算 `∇_{a_1} Q`，再用参考行为流 `f_β` 精确回传。
- **直接支撑具身操作后训练**：在动作块（`h=5`）高维多模态场景表现突出，并已被 [LWD](./paper-lwd-fleet-scale-rl.md)（16 台 AgiBot G1 机队 VLA 后训练）和 [SFEdit](./paper-sfedit-flow-policy-optimization.md) 等后续工作采用或作为强基线。

## 核心原理

固定观测 `s`，行为流策略 `f_β` 与目标策略 `f_θ`、critic 集成 `Q_φ`（`K=10`）同步训练。在线与 TD 自举采样使用确定性 ODE 积分（`T=10` 步）；策略抽取使用 memoryless SDE：

- 正向离散采样（`h = 1/T`，`σ_t = √(2(1-t+h)/(t+h))`）：`a_{t+h} = a_t + h(2f_θ - a_t/(t+h)) + √h σ_t z_t`（末步改用无噪慢速 ODE）。
- 终端与反向精简伴随：`g̃_1 = -τ ∇_{a_1} Q(s, a_1)`，沿行为流参考漂移 `2f_β - a_t/(t+h)` 做反向 VJP 递推：`g̃_{t-h} = g̃_t + h · VJP(2f_β - a_t/(t+h), g̃_t)`。
- 逐步回归损失：`L_AM(θ) = Σ_t ‖ 2(f_θ - f_β)/σ_t + σ_t g̃_t ‖²`（只对 `f_θ` 求参数梯度）。
- **超越 KL 支撑集的扩展变体**：
  - **QAM-FQL（QAM-F）**：再加一个 `W_2` 蒸馏的单步噪声条件策略 `μ_ω(s,z)` 联合最大化 `Q`；
  - **QAM-EDIT（QAM-E）**：在 `f_θ` 输出动作上叠加有界 `L_∞` 编辑策略 `Δa`（`‖Δa‖_∞ ≤ σ_a`）与自动熵调谐（目标熵 `-A/2`）。

```mermaid
flowchart TD
  DATA["离线数据 / 混合回放 (s, a, s', r)"] --> TD["悲观集成 TD 更新 critic Q (K=10)"]
  DATA --> BC["流匹配 BC 更新行为策略 f_β"]
  DATA --> SDE["受控 memoryless SDE 采样 (末步 slow ODE)"]
  SDE --> GRAD["无噪终点动作算 -τ ∇Q(s, a_1)"]
  GRAD --> VJP["沿目标行为流 f_β 反向 VJP 得精简伴随 g̃_t"]
  VJP --> AM["逐步回归 L_AM 更新 f_θ"]
  AM --> EXT["可选扩展: QAM-FQL (单步蒸馏) / QAM-EDIT (有界编辑)"]
  EXT --> ODE["确定性 ODE (T=10) 用于自举与执行"]
  ODE --> TD
```

## 源码运行时序图

以下时序严格对齐官方仓库 [`ColinQiyangLi/qam`](https://github.com/ColinQiyangLi/qam)（`main.py`、`agents/qam.py`）：

```mermaid
sequenceDiagram
  autonumber
  participant Main as main.py
  participant DS as Dataset / ReplayBuffer
  participant Agent as QAMAgent (agents/qam.py)
  participant Slow as target_actor_slow (f_β)
  participant Fast as actor_fast (f_θ)
  participant Critic as critic / target_critic

  Main->>DS: sample_sequence(batch_size, horizon_length)
  DS-->>Main: batch (含动作块)
  Main->>Agent: update(batch) -> total_loss
  Agent->>Critic: critic_loss (next_actions 经 ODE 采样 + clip, 悲观集成 TD)
  Agent->>Slow: flow_loss (线性插值 BC 更新 actor_slow)
  Agent->>Agent: adj_matching(obs, adj_rng)
  loop i = 0 .. flow_steps-1
    Agent->>Fast: 非末步前向 SDE 采样
    Agent->>Slow: 末步确定性 Euler ODE
  end
  Agent->>Critic: jax.grad 计算终点动作梯度 -inv_temp * ∇Q
  loop i = flow_steps-1 downto 0
    Agent->>Slow: jax.vjp 沿 2*f_β - x/(t+h) 反向递推 adj
  end
  Agent->>Fast: 最小化 adj_loss ((fine-base)*2/sigma + sigma*adj)²
  Agent->>Agent: 可选 fql_alpha>0 或 edit_scale>0 分支
  Agent->>Agent: target_update (用旧 params 做 EMA 更新 target_critic/actor_slow)
```

关键复现路径：`MUJOCO_GL=egl python main.py --run_group=reproduce --agent=agents/qam.py --tags=QAM --seed=10001 --env_name=cube-triple-play-singletask-task2-v0 --sparse=False --horizon_length=5 --agent.action_chunking=True --agent.inv_temp=3.0 --agent.fql_alpha=0.0 --agent.edit_scale=0.0`。

**与 `RLinf/RLinf#1811` PyTorch 移植对照**（`ruio248/RLinf@9a968d70`，**PR 仍为 open**）：`rlinf/algorithms/qam.py` 用 `adjoint_targets` 与 `qam_loss` 复刻了核心 QAM 路径，并将 `target_update` 显式写在 `optimizer.step()` 之前以对齐 JAX `apply_loss_fn` 读取旧 `params` 的语义；但未实现 `QAM-FQL`、`QAM-EDIT` 与 `residual=True` 模式。

## 实验与评测

OGBench 10 域 50 任务离线 RL（Table 1，1M 步、12 seeds，`cube/scene/puzzle` 用动作块 `h=5`；含 `2026-05-09` QSM bug 修复后数据）：

| 方法 | 类别 | al | ag | hm | hl | scene | p33 | p44 | c2 | c3 | c4 | **all (50 任务)** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ReBRAC | Gaussian | 94 | 57 | 69 | 17 | 65 | 79 | 0 | 9 | 1 | 9 | 40 [39,41] |
| FBRAC | Backprop | 2 | 0 | 39 | 0 | 50 | 0 | 15 | 0 | 0 | 0 | 11 [10,12] |
| BAM | Backprop (SDE) | 84 | 1 | 60 | 5 | 98 | 56 | 0 | 47 | 3 | 0 | 35 [34,36] |
| FQL | Backprop (蒸馏) | 76 | 0 | 68 | 9 | 78 | 70 | 5 | 46 | 3 | 2 | 36 [34,37] |
| FAWAC | Adv. Weighted | 17 | 0 | 24 | 0 | 38 | 3 | 0 | 2 | 0 | 0 | 8 [8,9] |
| QSM (+BC) | Guidance | 90 | 24 | 82 | 6 | 78 | 57 | 0 | 33 | 6 | 19 | 39 [38,40] |
| DSRL | Post-proc | 61 | 3 | 53 | 3 | 99 | 87 | 0 | 74 | 1 | 2 | 38 [38,39] |
| IFQL | Post-proc | 36 | 1 | 86 | 24 | 84 | 100 | 0 | 11 | 0 | 2 | 34 [34,35] |
| **QAM** | AM | 81 | 18 | 67 | 11 | 97 | 100 | 0 | 64 | 3 | 3 | **44 [44,45]** |
| **QAM-F** | AM + FQL | 83 | 12 | 65 | 12 | 95 | 99 | 6 | 65 | 3 | 14 | **45 [45,46]** |
| **QAM-E** | AM + EDIT | 83 | 1 | 59 | 2 | 97 | 100 | 39 | 65 | 5 | 6 | **46 [45,47]** |

离线到在线微调中，`QAM-E` 整体最稳健并在 `cube-triple` 等任务领先。敏感性分析表明逆温度 `τ` 影响最大，梯度裁剪与大 critic 集成（`K=10`）有明确增益，流步数 `T=10` 已足够。

## 结论

**QAM 是流策略离线/离线到在线 RL 中兼具理论一致性、多步表达力与数值稳定性的代表方法，但仍受限于 critic 梯度质量与逆温度调参。**

1. **最优解与梯度利用同样重要**：同用 BPTT 的 BAM（35）远高于 FBRAC（11），同为无偏分布的 QAM（44）远高于不用梯度的 FAWAC（8），两者结合才有最佳增益。
2. **支撑集外推靠 `QAM-E` / `QAM-F`**：纯 KL 约束难以突破行为支撑集（`p44` 仅 0），叠加有界 `L_∞` 编辑后 `p44` 升至 39。
3. **调参优先级**：先调逆温度 `τ`（`inv_temp`），默认开启梯度裁剪、`K=10` critic 集成、`T=10` 流步数。
4. **注意 `2026-05-09` 数据修订**：官方仓库修复过早期 QSM 实现 bug（离线均分 42→39，在线略升），对比时请使用 v4 论文与最新 `exp_data/`。
5. **工程生态边界**：上游 `RLinf/RLinf#1811` PyTorch 移植尚未合并，生产使用需以官方 JAX 仓为准或自行审计 fork 分支。

## 工程实践

- **公共默认超参**：batch 256、`γ=0.99`（`humanoidmaze`/`antmaze-giant` 用 `0.995`）、Adam `lr=3e-4`、EMA `tau=0.005`、悲观系数 `ρ=0.5`（`hl` 用 `0`）、`best_of_n=1`。
- **动作裁剪**：源码默认 `clip_adj=True`，在 `[-1,1]` 裁剪后对 critic 求导；超出边界的维度梯度为零。
- **原文勘误**：`arXiv:2601.14234v4` 式 (4)(17) 将流匹配目标误印为 `x_1+x_0`（源码 `agents/qam.py` 正确实现为 `x_1 - x_0`）；式 (26) 标准差 `1/K` 印刷位置偏离根号内。

## 与其他工作对比

| 维度 | FBRAC / BAM | FQL | OTQL | SFEdit | QAM |
|---|---|---|---|---|---|
| 策略优化机制 | 直接穿过生成链 BPTT | 蒸馏为单步策略 | 优势加权 OT 耦合 | 近端动作编辑 + iQAM | 精简伴随逐步回归 |
| 保留多步表达力 | 是 | 否 | 是（2–3 步） | 是 | 是（默认 10 步） |
| 收敛至 `π_β exp(τQ)` | FBRAC 否 / BAM 是 | 近似 | 近似 | 固定 critic 定理 | 是 |
| 真机验证 | — | — | KUKA IIWA（半离线） | Franka FR3（+π₀.₅ 冻结教师） | 论文仅仿真（LWD 后续做真机机队） |

## 局限与风险

- **病态 Critic 梯度风险**：过度依赖 `∇_a Q` 在 critic 拟合不佳时会导致优化失稳；目前靠梯度裁剪缓解，缺乏值与梯度的更原则性融合（§7）。
- **无直接真机实验**：QAM 论文仅在 OGBench 仿真中验证（后续 [LWD](./paper-lwd-fleet-scale-rl.md) 将其用于真机机队 VLA 后训练）。
- **纯 KL 支撑集限制**：最优动作在行为策略下概率极低时（如 `p44`），基础 QAM 得分 0，需引入 `QAM-E` 或 `QAM-F`。
- **超参敏感**：`τ` 需按域调参（如 4 seeds × 2 任务扫参）。

## 关联页面

- [Adjoint Matching](./paper-adjoint-matching.md)
- [Flow Matching for Generative Modeling](./paper-flow-matching-generative-modeling.md)
- [SFEdit](./paper-sfedit-flow-policy-optimization.md)
- [OTQL](./paper-otql-flow-policy-steering.md)
- [LWD（机队规模 VLA RL）](./paper-lwd-fleet-scale-rl.md)
- [最优控制视角下的流策略优化全景](../queries/flow-policy-optimal-control-map.md)
- [流匹配与具身策略](../concepts/flow-matching-embodied-policy.md)
- [强化学习](../methods/reinforcement-learning.md)
- [Action Chunking](../methods/action-chunking.md)
- [Diffusion Policy](../methods/diffusion-policy.md)
- [扩散与流匹配策略纵深路线](../../roadmap/depth-robotics-diffusion-dit-flow.md)
- [模仿学习纵深路线](../../roadmap/depth-imitation-learning.md)

## 参考来源

- [QAM 论文归档（arXiv:2601.14234v4）](../../sources/papers/qam_arxiv_2601_14234.md)
- [QAM 项目页归档](../../sources/sites/qam.md)
- [ColinQiyangLi/qam 官方仓库归档](../../sources/repos/qam.md)
- [TJU强化学习实验室公众号解读（2026-12-14）](../../sources/blogs/wechat_tju_rl_lab_flow_policy_optimal_control_2026-12-14.md)

## 推荐继续阅读

- [arXiv:2601.14234v4 原文 HTML](https://arxiv.org/html/2601.14234v4)
- [QAM 官方代码（ColinQiyangLi/qam）](https://github.com/ColinQiyangLi/qam)
- [RLinf PR #1811（open）](https://github.com/RLinf/RLinf/pull/1811)
