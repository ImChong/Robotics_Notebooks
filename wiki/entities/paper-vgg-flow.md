---
type: entity
project_id: vgg-flow
tags: [paper, flow-matching, optimal-control, rlhf, alignment, cuhk, cuhk-sz, university-of-tubingen, microsoft, mila]
status: complete
updated: 2026-12-28
arxiv: "2512.05116"
venue: NeurIPS 2025
project: https://vggflow25.github.io/
code: https://github.com/lzzcd001/vggflow
original: ../../sources/papers/vgg_flow_arxiv_2512_05116.md
sources:
  - ../../sources/papers/vgg_flow_arxiv_2512_05116.md
  - ../../sources/sites/vggflow.md
  - ../../sources/repos/vggflow.md
  - ../../sources/blogs/wechat_tju_rl_lab_flow_policy_optimal_control_2026-12-14.md
related:
  - ./paper-flow-matching-generative-modeling.md
  - ./paper-adjoint-matching.md
  - ./paper-qam.md
  - ../concepts/flow-matching-embodied-policy.md
  - ../methods/reinforcement-learning.md
  - ../methods/diffusion-policy.md
  - ../queries/flow-policy-optimal-control-map.md
summary: "VGG-Flow（NeurIPS 2025）用确定性最优控制与 HJB 价值梯度一致性条件对齐预训练流匹配模型，无需转成 SDE 或求解伴随 ODE；在 SD3 三类奖励上兼顾奖励提升、多样性与先验保持。"
---

# VGG-Flow：Value Gradient Guidance for Flow Matching Alignment（NeurIPS 2025）

| 项 | 内容 |
|---|---|
| 作者 | Zhen Liu, Tim Z. Xiao, Carles Domingo-Enrich, Weiyang Liu, Dinghuai Zhang |
| 机构 | 香港中文大学（CUHK）、香港中文大学（深圳）（CUHK-Shenzhen）、图宾根大学（University of Tübingen）、微软研究院（Microsoft Research）、蒙特利尔学习算法研究所（Mila） |
| 会议 / 版本 | NeurIPS 2025 · [arXiv:2512.05116v2](https://arxiv.org/abs/2512.05116)（2026-03-03；v1: 2025-12-04） |
| 开源状态 | **已开源** — [`lzzcd001/vggflow`](https://github.com/lzzcd001/vggflow)（SD3 LoRA 实现；**仓库未声明 LICENSE**） |

## 一句话定义

**VGG-Flow 把预训练流匹配模型的奖励对齐建模为带二次速度偏移惩罚的确定性最优控制问题，通过 HJB 价值梯度一致性条件学习摊销的价值梯度场 `g_φ ≈ ∇V`，直接指导残差速度场更新，从而避免随机化改写与串行伴随 ODE 求解。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VGG-Flow | Value Gradient Guidance for Flow Matching Alignment | 本文算法：以价值梯度场引导流匹配残差速度对齐 |
| HJB | Hamilton–Jacobi–Bellman | 连续时间最优控制动态规划偏微分方程 |
| PMP | Pontryagin's Maximum Principle | 庞特里亚金最大值原理（沿轨迹反向求解伴随 ODE） |
| ODE | Ordinary Differential Equation | 确定性常微分方程采样动力学 |
| AM | Adjoint Matching | 本文核心对比基线：随机最优控制下的精简伴随匹配 |
| HPSv2 | Human Preference Score v2 | 文生图人类偏好评测与奖励模型之一 |
| FID | Fréchet Inception Distance | 衡量微调模型相对基座模型的先验保持度 |

## 为什么重要

- 直接对流匹配多步 ODE 采样图做截断反传（ReFL / DRaFT）易陷入奖励骇客、丢失多样性与基座先验。
- 将 ODE 改为等效 SDE 后再解伴随 ODE（Adjoint Matching）虽具有严格 KL 倾斜分布保证，但每条轨迹需反向串行通过模型多次；VGG-Flow 尝试在纯确定性 ODE 上以摊销式价值梯度场提供局部监督，支持转移子采样与低显存微调。
- 对机器人流策略后训练的启发：若存在可微奖励或 critic 梯度，HJB 局部一致性提供了与“伴随反传”互补的第三条信用分配路径（注：本文实验仅在文生图 SD3 上进行）。

## 核心原理

在 `t ∈ [0,1]`、`ẋ_t = v_θ(x_t, t) = v_base(x_t, t) + ṽ_θ(x_t, t)` 下最小化确定性控制目标：

`min_θ E [ (λ/2) ∫_0^1 ‖ṽ_θ(x_t, t)‖² dt - r(x_1) ]`

由 HJB 方程的一阶最优条件直接得出 **Value Gradient Matching**：`ṽ*(x,t) = -(1/λ) ∇V(x,t) = -β ∇V(x,t)`（`β = 1/λ`）。相比直接拟合标量 `V`，论文直接参数化价值梯度网络 `g_φ(x,t) ≈ ∇V(x,t)`，对 HJB 求空间梯度得到一致性 PDE 残差损失 `L_consistency(φ)` 与终点边界损失 `L_boundary(φ) = ‖g_φ(x_1,1) + ∇r(x_1)‖²`，并用 `L_matching(θ) = ‖ṽ_θ(x_t,t) + β g_φ(x_t,t)‖²` 仅更新 `θ`。

为加速收敛，论文利用单步 Euler 预测 `x̂_1 = x_t + (1-t) sg(v(x_t,t))` 将 `g_φ` 参数化为启发式奖励梯度与可学习残差之和：`g_φ(x,t) = -η_t sg(∇_{x_t} r(x̂_1)) + ν_φ(x_t,t)`（默认 `η_t = t²`）。

```mermaid
flowchart TD
  BASE["预训练流模型 v_base"] --> SAMP["ODE 采样轨迹 (x_t, t)"]
  CURR["当前策略 v_θ = v_base + ṽ_θ"] --> SAMP
  SAMP --> EUL["单步 Euler 外推 x̂_1 + 奖励梯度"]
  EUL --> VNET["价值梯度网络 g_φ = -η_t sg(∇r(x̂_1)) + ν_φ"]
  VNET --> CONS["有限差分 HJB 一致性损失 + 边界损失 (更新 φ)"]
  VNET --> MATCH["速度梯度匹配损失 ‖ṽ_θ + β g_φ‖² (仅更新 θ)"]
  MATCH --> CURR
```

## 源码运行时序图

以下时序严格对齐官方仓库 [`lzzcd001/vggflow`](https://github.com/lzzcd001/vggflow)（`train_vggflow.py`、`lib/vggflow/algorithm.py`）：

```mermaid
sequenceDiagram
  autonumber
  participant CLI as train_vggflow.py
  participant Sampler as TrajectorySampler
  participant Trainer as VGGFlowTrainer
  participant Algo as VGGFlowAlgorithm
  participant RefModel as SD3 Transformer (adapters off)
  participant VNet as ValueNetworkWrapper

  CLI->>CLI: setup_models (SD3 LoRA + value_net)
  loop 每个 epoch
    CLI->>Sampler: sample_epoch(transformer, epoch)
    Sampler-->>CLI: samples (轨迹, prompts, rewards)
    CLI->>Trainer: train_inner_epoch(samples)
    Trainer->>Algo: compute_velocity_target(xt, timestep, sigma)
    Algo->>Algo: 单步 Euler 外推 x1_pred 并算 rgrad
    Algo->>RefModel: disable_adapters() 前向得 velocity_target_raw
    Algo->>VNet: forward(xt, timestep) 得 value_correction
    Algo-->>Trainer: velocity_target, nabla_V
    Trainer->>Algo: compute_value_consistency_loss(...)
    Algo->>VNet: t-eps 与 x+eps*g_dir 有限差分
    Algo->>RefModel: x+eps*nabla_V 有限差分
    Algo-->>Trainer: loss_consistency, loss_terminal
    Trainer->>Trainer: 反向更新 LoRA θ 与 value_net φ
  end
```

关键复现路径：`torchrun --standalone --nproc_per_node=2 train_vggflow.py --config=config/aesthetic.py --seed=1 --exp_name=exp_aesthetic`；有限差分步长硬编码在 `VGGFlowAlgorithm`（`eps_step = 1e-4`, `eps_time = 1e-4`）。

## 实验与评测

在 `Stable Diffusion 3`（20 步 Euler、LoRA rank=8、400 更新步、有效 batch=32、3 seeds、on-policy 无回放）上的 Table 1 结果：

| 方法 | Aesthetic Reward ↑ | Aesthetic Diversity ↑ | Aesthetic FID ↓ | HPSv2 Reward (×10⁻¹) ↑ | PickScore Reward ↑ |
|---|---|---|---|---|---|
| Base (SD3) | 5.99 ± 0.01 | 23.12 ± 0.15 | 212 ± 5 | 2.80 ± 0.05 | 21.81 ± 0.02 |
| ReFL | 10.00 ± 0.31 | 5.59 ± 1.33 | 1338 ± 191 | 3.87 ± 0.01 | 23.19 ± 0.05 |
| DRaFT | 9.54 ± 0.14 | 7.78 ± 0.60 | 1518 ± 111 | 3.76 ± 0.02 | 23.00 ± 0.08 |
| AM | 6.87 ± 0.17 | 22.34 ± 2.39 | 465 ± 93 | 3.59 ± 0.03 | 22.78 ± 0.04 |
| VGG-Flow-PMP | 7.52 ± 0.16 | 11.17 ± 1.67 | 1170 ± 213 | 3.57 ± 0.05 | 22.10 ± 3.61 |
| **VGG-Flow** | **8.24 ± 0.07** | **22.12 ± 0.17** | **375 ± 25** | **3.86 ± 0.03** | **23.21 ± 0.05** |

消融显示：`η_t = t` 比默认 `η_t = t²` 收敛更快但最终 Pareto 权衡接近；转移子采样率 25% 与 50% 差异不显著；更大 `β` 加速奖励提升但牺牲先验保持。

## 结论

**VGG-Flow 用摊销价值梯度场替代串行伴随 ODE，在文生图流模型上实现了兼顾效率与先验保持的对齐，但本质上是 KL 正则的松弛近似。**

1. **适用场景优先**：适合有平滑可微终端奖励、算力预算受限且希望直接微调确定性 ODE 流速场的场景。
2. **先看 Pareto 前沿而非终步奖励**：ReFL/DRaFT 终端 Aesthetic 达 9.5–10.0 但多样性崩塌至 5.6–7.8、FID 飙升至 1300+，单看奖励会被奖励骇客误导。
3. **有限差分偏差需留意**：源码用 `stop-gradient` + 有限差分规避二阶导，梯度估计误差会影响理论一致性。
4. **未覆盖机器人动作控制**：尚无连续控制 / 具身操作实验，迁移至 critic 引导的 RL 策略时需额外处理动作价值网络 `Q(s,a)` 的非平滑性与分布外梯度噪声。
5. **合规提醒**：官方仓库 `lzzcd001/vggflow` 未附 LICENSE，工程复用前需确认许可。

## 工程实践

- **关键超参**：默认 `β` 为 Aesthetic `5e4`、HPSv2 `3e7`、PickScore `5e5`；边界损失权重 `α = 10000`；学习率 `5e-4`（AdamW）；奖励梯度按 batch 80% 分位数裁剪；每条轨迹均分 5 个 bin 各采 1 步。
- **CFG 处理**：`w_CFG = 5.0`，对无条件速度分支停止梯度以加速收敛。
- **原文勘误**：`arXiv:2512.05116v2` §3.1 式 (1) 误将条件速度写成 `u(x_t|x_1) = (1-t)x_t + tx_1`（应为插值状态 `x_t`）；仓库 README BibTeX 中作者顺序与论文 v2 原文略有出入。

## 与其他工作对比

| 维度 | ReFL / DRaFT | Adjoint Matching | VGG-Flow |
|---|---|---|---|
| 控制动力学 | 直接截断计算图反传 | Memoryless SDE + 精简伴随 ODE | 确定性 ODE + HJB 一致性 |
| 分布保证 | 无（易模式崩塌） | 严格收敛到 `p_base exp(r)` | 松弛近似（小 `λ` 下近似 KL） |
| 额外组件 | 无 | 参考模型反向 VJP | 需额外训练价值梯度网络 `g_φ` |
| 子采样友好性 | 支持截断 | 需完整反向解伴随 ODE | 原生支持转移子采样 |

## 局限与风险

- **理论松弛**：二次速度代价仅在较小 `λ` 下近似理想 KL 正则分布（§6）。
- **数值近似偏差**：有限差分与禁用二阶导会引入系统偏差（§6、Appendix C.1）。
- **探索与崩塌**：为在有限预算下快速收敛，所选超参在理论上更易出现模式崩塌（§6）。
- **域迁移未验证**：实验仅限于 SD3 图像生成，未在具身/机器人策略上评测。

## 关联页面

- [Flow Matching for Generative Modeling](./paper-flow-matching-generative-modeling.md)
- [Adjoint Matching](./paper-adjoint-matching.md)
- [Q-learning with Adjoint Matching (QAM)](./paper-qam.md)
- [最优控制视角下的流策略优化全景](../queries/flow-policy-optimal-control-map.md)
- [流匹配与具身策略](../concepts/flow-matching-embodied-policy.md)
- [强化学习](../methods/reinforcement-learning.md)
- [Diffusion Policy](../methods/diffusion-policy.md)
- [扩散与流匹配策略纵深路线](../../roadmap/depth-robotics-diffusion-dit-flow.md)

## 参考来源

- [VGG-Flow 论文归档（arXiv:2512.05116v2）](../../sources/papers/vgg_flow_arxiv_2512_05116.md)
- [VGG-Flow 项目页归档](../../sources/sites/vggflow.md)
- [lzzcd001/vggflow 仓库归档](../../sources/repos/vggflow.md)
- [TJU强化学习实验室公众号解读（2026-12-14）](../../sources/blogs/wechat_tju_rl_lab_flow_policy_optimal_control_2026-12-14.md)

## 推荐继续阅读

- [arXiv:2512.05116v2 原文 HTML](https://arxiv.org/html/2512.05116v2)
- [VGG-Flow 官方代码（lzzcd001/vggflow）](https://github.com/lzzcd001/vggflow)
