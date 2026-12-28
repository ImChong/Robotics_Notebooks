---
type: query
tags: [query, flow-matching, optimal-control, rl, adjoint-matching, vgg-flow, qam]
status: complete
updated: 2026-12-28
original:
  - ../../sources/papers/lipman_flow_matching_arxiv_2210_02747.md
  - ../../sources/papers/vgg_flow_arxiv_2512_05116.md
  - ../../sources/papers/adjoint_matching_arxiv_2409_08861.md
  - ../../sources/papers/qam_arxiv_2601_14234.md
sources:
  - ../../sources/blogs/wechat_tju_rl_lab_flow_policy_optimal_control_2026-12-14.md
  - ../../sources/papers/lipman_flow_matching_arxiv_2210_02747.md
  - ../../sources/papers/vgg_flow_arxiv_2512_05116.md
  - ../../sources/papers/adjoint_matching_arxiv_2409_08861.md
  - ../../sources/papers/qam_arxiv_2601_14234.md
  - ../../sources/repos/qam.md
related:
  - ../entities/paper-flow-matching-generative-modeling.md
  - ../entities/paper-vgg-flow.md
  - ../entities/paper-adjoint-matching.md
  - ../entities/paper-qam.md
  - ../entities/paper-sfedit-flow-policy-optimization.md
  - ../entities/paper-otql-flow-policy-steering.md
  - ../concepts/flow-matching-embodied-policy.md
  - ../concepts/backpropagation.md
  - ../methods/reinforcement-learning.md
summary: "从最优控制视角横向串起 BPTT、VGG-Flow、Adjoint Matching 与 QAM：对比它们在多步流策略信用分配中的动力学假设、正则语义、计算瓶颈与工程选型。"
---

# 最优控制视角下的流策略优化全景

> **Query 产物**：本页由以下问题触发：「流匹配策略生成一步动作需要迭代 K 步，而奖励/critic 梯度只在终点给出，BPTT、VGG-Flow、Adjoint Matching 与 QAM 各自如何把终点梯度分配到中间生成步，工程上如何选型？」
> 综合来源：[Flow Matching](../entities/paper-flow-matching-generative-modeling.md)、[VGG-Flow](../entities/paper-vgg-flow.md)、[Adjoint Matching](../entities/paper-adjoint-matching.md)、[QAM](../entities/paper-qam.md)、[流匹配与具身策略](../concepts/flow-matching-embodied-policy.md)、[反向传播](../concepts/backpropagation.md)

## 一句话定义

**多步流策略的后训练本质是一个有限时域最优控制（OC）信用分配问题：直接 BPTT 易受受控网络 Jacobian 连乘干扰，VGG-Flow 用确定性 HJB 价值梯度场摊销求解，Adjoint Matching 用 memoryless SDE + 精简伴随实现无偏分布对齐，QAM 则把 AM 接入 TD 学习并落地到连续动作控制。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| OC / SOC | Optimal Control / Stochastic Optimal Control | 确定性/随机最优控制框架 |
| HJB | Hamilton–Jacobi–Bellman | 连续时间动态规划偏微分方程 |
| PMP | Pontryagin's Maximum Principle | 庞特里亚金最大值原理（沿轨迹反推伴随） |
| BPTT | Backpropagation Through Time | 直接沿 K 步去噪/积分轨迹反向传播 |
| AM | Adjoint Matching | 用精简伴随回归对齐 `p_base exp(r)` |
| QAM | Q-learning with Adjoint Matching | 将 AM 用于连续动作 TD 学习与动作块策略抽取 |
| VJP | Vector–Jacobian Product | 反向递推伴随状态所需的向量–雅可比乘积 |

## 为什么重要

在具身智能与文生图领域，流匹配（Flow Matching）能用多步确定性积分表达多模态连续分布，但 RL/偏好对齐需要在终点 `X_1`（动作 `a` 或图像）处接收一阶奖励/critic 梯度并回传至所有中间生成步 `k = 0, …, K-1`。若不厘清四条路线的控制动力学假设、正则项意义和计算代价，容易误把经验性截断反传或未合并移植当作无偏基线。

## TL;DR 决策路径

```mermaid
flowchart TD
  START["流策略后训练: 终点有可微奖励 r(x) 或 Q(s,a)"] --> Q1{"需要严格的终点 KL 倾斜分布保证 p_base exp(r)?"}
  Q1 -->|是, 且为文生图/奖励微调| AM["选 Adjoint Matching (memoryless SDE + 精简伴随)"]
  Q1 -->|是, 且为连续控制 / 动作块 RL| QAM["选 QAM (需要突破行为支撑集时用 QAM-E / QAM-F)"]
  Q1 -->|否, 算力受限且接受松弛近似| VGG["选 VGG-Flow (确定性 ODE + 摊销价值梯度场)"]
  Q1 -.->|仅当可接受早停与模式崩塌风险| BPTT["ReFL / DRaFT / 截断 BPTT"]
```

## 四条路线横向对比

| 维度 | 截断 BPTT（ReFL/DRaFT/FBRAC） | VGG-Flow（NeurIPS 2025） | Adjoint Matching（ICLR 2025） | QAM（ICLR 2026） |
|---|---|---|---|---|
| **控制动力学** | 确定性 ODE 计算图 | 确定性 ODE | Memoryless SDE（`X_0 ⊥ X_1`） | Memoryless SDE（推理仍走 ODE） |
| **分布正则语义** | 无显式 KL（依赖早停） | 二次速度偏移代价（小 `λ` 近似 KL） | **严格路径 KL = 控制能量** | **严格行为正则 `π_β exp(τQ)`** |
| **中间步信号构造** | 沿受控网络 Jacobian 连乘 | 摊销价值梯度场 `g_φ ≈ ∇V`（有限差分 HJB 一致性） | 沿参考漂移 VJP 递推精简伴随 `ã_t` | 沿行为流 `2f_β - a_t/(t+h)` VJP 递推 `g̃_t` |
| **是否依赖受控模型 Jacobian** | 是（易衰减/爆炸） | 否（但需额外训练 `g_φ`） | 否（仅依赖参考模型） | 否（仅依赖行为模型 `f_β`） |
| **主要计算/估计瓶颈** | 梯度不稳定、模式崩塌 | 有限差分偏差、`g_φ` 拟合质量 | 沿轨迹串行计算参考 VJP | 病态 critic 梯度、串行 VJP、`τ` 调参 |
| **官方验证域** | 图像 / 控制 | SD3 文生图（未做机器人） | 内部 FM / SD 1.5 文生图 | OGBench 50 任务（动作块 `h=5`） |
| **开源现状（2026-12-28）** | 各论文分散实现 | `lzzcd001/vggflow`（无 LICENSE） | `microsoft/soc-fine-tuning-sd`（MIT） | `ColinQiyangLi/qam`（MIT）；`RLinf#1811` open |

## 关键数学桥梁（与代码对照）

1. **为什么确定性 ODE 不能直接算路径 KL？** 一步 Euler 更新哪怕只偏移 `ε`，两个单点 Dirac 分布之间的条件 KL 即为无穷大；因此 AM 必须引入同边缘参考 SDE（非零扩散系数 `σ_t > 0`），让受控与参考过程共享支撑集，并借助 **memoryless 噪声调度**消除起点 `X_0` 偏移。
2. **为什么参考漂移是 `2v - x/t`？** 在线性插值 `X_t = (1-t)Z + tA` 下，score 恒等式给出参考 SDE 漂移的 `2` 倍速度减 `X_t/t` 项；离散化从 `t=0` 起步时为避除零将分母移至 `t+h`，且 `σ(t) = √(2(1-t+h)/(t+h))`。
3. **为何不能直接拿未合并 PR 当生产基线？** 公众号解读（`TJU强化学习实验室`，2026-12-14）逐行分析了作者本人提交的 `RLinf/RLinf#1811`（`rlinf/algorithms/qam.py`）；截至 `2026-12-28` 该 PR 仍为 `open`，且相比官方 JAX 版省略了 `QAM-FQL`、`QAM-EDIT` 与 `residual` 分支。

## 机器人与后续演化

- 动作块高维多模态控制：QAM 在 OGBench `scene/p33/c2` 验证了动作块有效性，[LWD](../entities/paper-lwd-fleet-scale-rl.md) 进一步将其用于 16 台真机 VLA 后训练。
- 与编辑/传输路线互补：[SFEdit](../entities/paper-sfedit-flow-policy-optimization.md) 引入近端动作编辑器与 `iQAM`（积分因子离散伴随）；[OTQL](../entities/paper-otql-flow-policy-steering.md) 走优势加权条件最优传输耦合，兼顾后训练与少步加速（2–3 步）。

## 一句话记忆

**确定性 HJB 用额外价值梯度网络换子采样灵活性（VGG-Flow），随机 memoryless SOC 用精简伴随换严格 KL 分布保证（AM），接到 TD 与动作块即成为 QAM。**

## 关联页面

- [Flow Matching for Generative Modeling](../entities/paper-flow-matching-generative-modeling.md)
- [VGG-Flow](../entities/paper-vgg-flow.md)
- [Adjoint Matching](../entities/paper-adjoint-matching.md)
- [Q-learning with Adjoint Matching (QAM)](../entities/paper-qam.md)
- [SFEdit](../entities/paper-sfedit-flow-policy-optimization.md)
- [OTQL](../entities/paper-otql-flow-policy-steering.md)
- [流匹配与具身策略](../concepts/flow-matching-embodied-policy.md)
- [反向传播](../concepts/backpropagation.md)
- [强化学习](../methods/reinforcement-learning.md)
- [扩散与流匹配策略纵深路线](../../roadmap/depth-robotics-diffusion-dit-flow.md)

## 参考来源

- [TJU强化学习实验室：论文分享｜最优控制视角下的流策略优化（2026-12-14）](../../sources/blogs/wechat_tju_rl_lab_flow_policy_optimal_control_2026-12-14.md)
- [Flow Matching 论文归档（arXiv:2210.02747v2）](../../sources/papers/lipman_flow_matching_arxiv_2210_02747.md)
- [VGG-Flow 论文归档（arXiv:2512.05116v2）](../../sources/papers/vgg_flow_arxiv_2512_05116.md)
- [Adjoint Matching 论文归档（arXiv:2409.08861v5）](../../sources/papers/adjoint_matching_arxiv_2409_08861.md)
- [QAM 论文归档（arXiv:2601.14234v4）](../../sources/papers/qam_arxiv_2601_14234.md)
- [ColinQiyangLi/qam 官方仓库归档](../../sources/repos/qam.md)

## 推荐继续阅读

- [RLinf PR #1811（open）](https://github.com/RLinf/RLinf/pull/1811)
- [MIT 6.S184: Flow Matching & Diffusion Models](../overview/mit-flow-matching-diffusion-2026.md)
