---
type: entity
project_id: adjoint-matching
tags: [paper, flow-matching, diffusion, stochastic-optimal-control, rlhf, meta]
status: complete
updated: 2026-12-28
arxiv: "2409.08861"
venue: ICLR 2025
openreview: https://openreview.net/forum?id=xQBRrtQM8u
code: https://github.com/microsoft/soc-fine-tuning-sd
original: ../../sources/papers/adjoint_matching_arxiv_2409_08861.md
sources:
  - ../../sources/papers/adjoint_matching_arxiv_2409_08861.md
  - ../../sources/repos/soc-fine-tuning-sd.md
  - ../../sources/blogs/wechat_tju_rl_lab_flow_policy_optimal_control_2026-12-14.md
related:
  - ./paper-flow-matching-generative-modeling.md
  - ./paper-qam.md
  - ./paper-vgg-flow.md
  - ../concepts/flow-matching-embodied-policy.md
  - ../concepts/backpropagation.md
  - ../methods/reinforcement-learning.md
  - ../methods/diffusion-policy.md
  - ../queries/flow-policy-optimal-control-map.md
summary: "Adjoint Matching（ICLR 2025）用 memoryless 噪声调度消除 SOC 微调的初始值函数偏差，并提出精简伴随（lean adjoint）回归目标，首次为流匹配与扩散模型给出可严格收敛到倾斜分布 p_base exp(r) 的奖励微调算法。"
---

# Adjoint Matching（ICLR 2025）

| 项 | 内容 |
|---|---|
| 作者 | Carles Domingo-Enrich, Michal Drozdzal, Brian Karrer, Ricky T. Q. Chen |
| 机构 | Meta AI FAIR（FAIR, Meta） |
| 会议 / 版本 | ICLR 2025 · [arXiv:2409.08861v5](https://arxiv.org/abs/2409.08861)（2025-01-07；v1: 2024-09-13） |
| 开源状态 | **已开源** — [`microsoft/soc-fine-tuning-sd`](https://github.com/microsoft/soc-fine-tuning-sd)（MIT，面向 Stable Diffusion 1.5；非论文内部 latent Flow 模型） |

## 一句话定义

**Adjoint Matching 把流匹配和扩散模型的奖励微调建模为带 memoryless 噪声调度的随机最优控制（SOC）问题，并通过删去最优处条件均值为零的反馈 Jacobian 项构造“精简伴随”最小二乘回归目标，严格收敛到目标倾斜分布 `p*(x) ∝ p_base(x) exp(r(x))`。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| AM | Adjoint Matching | 本文算法：基于精简伴随的 SOC 回归微调 |
| SOC | Stochastic Optimal Control | 随机最优控制，路径 KL 对应二次控制能量 |
| PMP | Pontryagin's Maximum Principle | 庞特里亚金最大值原理（标准伴随 ODE） |
| VJP | Vector–Jacobian Product | 向量–雅可比乘积，用于反向递推伴随状态 |
| LCT | Loss Clipping Threshold | AM 工程上抑制早期步大梯度淹没末段的裁剪阈值 |
| DDIM | Denoising Diffusion Implicit Models | 扩散采样调度族，`η ≥ 1` 时满足 memoryless 条件 |
| CFG | Classifier-Free Guidance | 无分类器引导，与 SOC 微调联合使用时需权衡理论与范数稳定性 |

## 为什么重要

- **理论补齐**：确定性 ODE 路径间任意小扰动的路径 KL 都为无穷大；先前的扩散/流模型奖励微调（DRaFT、ReFL 等）缺乏严格的分布正则保证，需依赖敏感的早停。
- **消除起点偏差**：证明非 memoryless 噪声调度下起点 `X_0` 与终点 `X_1` 的相关性会导致“初始值函数偏差”，微调结果偏离 `p_base exp(r)`；而 memoryless 调度彻底去除 `X_0 ⊥ X_1` 依赖。
- **具身策略桥梁**：为后续 [QAM](./paper-qam.md) 等强化学习流策略优化奠定了直接的数学与算法底座——把 critic 动作梯度转化为无须穿过受控网络 BPTT 的逐步回归监督。

## 核心原理

1. **Memoryless 参考 SDE**：给定参考 ODE `dX_t = v_base(X_t, t) dt`，构造同边缘参考 SDE。对线性流 `X_t = (1-t)X_0 + tX_1`，唯一 memoryless 扩散系数为 `σ(t) = √(2(1-t)/t)`，对应参考漂移 `b(X_t,t) = 2v_base(X_t,t) - X_t/t`。由此使 `X_0 ⊥ X_1`，保证最优解严格倾斜终点而起点维持标准高斯。
2. **路径 KL → 二次控制能量**：在相同扩散系数下由 Girsanov 定理，路径 KL 等于 `∫_0^1 (1/2) ‖u_t‖² dt`，其中实际漂移修正为 `σ_t u_t`。
3. **精简伴随（Lean Adjoint）**：完整伴随方程含受控网络 `f_θ` 的 Jacobian，本质与直接 BPTT 等价且易失稳。AM 从随机 HJB 最优驻点条件导出反馈控制项在最优处的条件均值为零，将其删去得到仅依赖参考漂移 `b` 的反向 ODE：`dã_t = -∇_x b(X_t, t) ã_t dt`，终点边界 `ã_1 = -∇r(X_1)`（或与符号约定对齐）。
4. **回归损失**：`L_AM(θ) = E_X [ Σ_t ‖ 2(v_θ - v_base)/σ_t + σ_t ã_t ‖² ]`（轨迹与 `ã_t` 均 `stop-gradient`）。在正则条件下，期望回归在控制函数空间的唯一驻点仍是 `u*`。

```mermaid
flowchart TD
  BASE["参考流/扩散模型 v_base"] --> SDE["Memoryless SDE 采样轨迹 X_t (末步无噪 Euler)"]
  CTRL["受控模型 v_θ"] --> SDE
  SDE --> TERM["终点奖励梯度 ã_1 = -∇r(X̂_1)"]
  TERM --> LEAN["沿参考漂移 b 反向 VJP 递推精简伴随 ã_t"]
  BASE --> LEAN
  LEAN --> REG["逐步回归损失 ‖2(v_θ - v_base)/σ_t + σ_t ã_t‖² (LCT 裁剪)"]
  REG --> CTRL
```

## 源码运行时序图

以下时序严格对齐官方开源仓库 [`microsoft/soc-fine-tuning-sd`](https://github.com/microsoft/soc-fine-tuning-sd)（`src/train.py`、`src/trainers/am_trainer.py`，面向 Stable Diffusion 1.5）：

```mermaid
sequenceDiagram
  autonumber
  participant CLI as src/train.py
  participant PL as Lightning Trainer
  participant AM as AMTrainer
  participant Pipe as soc_pipeline (SOCDDIM η=1)
  participant Init as unet_init (冻结参考)

  CLI->>CLI: load_config + 创建 PromptDataModule & AMTrainer
  CLI->>PL: trainer.fit(am_trainer, datamodule)
  loop 每个 training_step
    PL->>AM: training_step(batch)
    AM->>Pipe: generate_trajectories(prompts, eta=1.0, store_traj=True)
    Pipe-->>AM: all_x_t, all_t, prompt_embeds
    AM->>AM: compute_adjoints: grad_rewards(all_x_t[:,-1])
    loop k = T-2 downto 0
      AM->>Init: grad_inner_product(all_x_t[:,k], a)
      Init-->>AM: VJP 梯度 + noise_pred_init
      AM->>AM: a += grad_inner_product (detach)
    end
    AM->>AM: sample_time_indices (60% 前后分层)
    AM->>AM: evaluate_controls + 分位数 EMA 裁剪损失
    AM-->>PL: train_loss 反向更新微调 UNet
  end
```

关键复现路径：`python src/train.py --config configs/multi_prompt.yaml`（在线）或 `configs/multi_prompt_buffer.yaml`（带 buffer 加速）。注意 `src/trainers/am_trainer.py` 使用分位数 EMA 裁剪，而论文 Appendix G.3 使用固定 `LCT = 1.6 × λ²`。

## 实验与评测

论文 Table 2（内部预训练 latent Flow Matching 512×512、ImageReward 微调、K=40、40k train / 1k test prompts、3 runs、2×A100 80GB、batch=40）：

| 方法 | 采样 `σ(t)` | ClipScore ↑ | PickScore ↑ | HPS v2 ↑ | DreamSim Diversity ↑ |
|---|---|---|---|---|---|
| Base model | `0` (ODE) | 28.32 ± 0.22 | 18.15 ± 0.07 | 17.89 ± 0.16 | 56.53 ± 1.52 |
| DPO | `0` | 27.77 ± 0.18 | 17.92 ± 0.07 | 17.30 ± 0.20 | 54.11 ± 1.50 |
| ReFL | `0` | 30.06 ± 0.63 | 19.07 ± 0.21 | 23.06 ± 0.41 | 32.69 ± 1.28 |
| DRaFT-1 | `0` | 30.95 ± 0.28 | 19.37 ± 0.06 | 24.37 ± 0.17 | 27.39 ± 1.14 |
| Cont. Adjoint (λ=12500) | `0` | 29.49 ± 0.32 | 18.98 ± 0.16 | 21.34 ± 0.53 | 48.41 ± 1.44 |
| Disc. Adjoint (λ=12500) | `0` | 29.28 ± 0.17 | 18.82 ± 0.14 | 19.73 ± 0.17 | 53.36 ± 2.48 |
| **Adj.-Matching (λ=2500)** | `0` | 31.64 ± 0.21 | 19.71 ± 0.09 | 24.12 ± 0.27 | 39.88 ± 1.59 |
| **Adj.-Matching (λ=12500)** | `0` | **31.65 ± 0.19** | **19.76 ± 0.08** | **24.49 ± 0.27** | **37.24 ± 1.57** |

每迭代墙钟开销（Appendix G.5）：AM **156 s** vs Discrete Adjoint **152 s** vs Continuous Adjoint **204 s**。

## 结论

**Adjoint Matching 用 memoryless 噪声调度解决“目标分布偏差”，用精简伴随解决“反传数值失稳”，是流/扩散奖励微调的基准理论工具。**

1. **必须加 memoryless 调度**：忽略 `X_0 ⊥ X_1` 会让微调同时偏移先验噪声分布，无法严格恢复 `p_base exp(r)`。
2. **数值偏移技巧是刚需**：实际实现需把 `σ(t)` 改写为 `√(2(1-t+h)/(t+h))`，并对末步采用无噪 ODE 更新，避免除零与末步噪声污染。
3. **LCT 裁剪保护末段信号**：精简伴随模长随反向时间近似指数增长，不裁剪会导致 `t≈0` 噪声淹没关键的后 25% 步梯度。
4. **微调步数约束推理步数上限**：40 步微调在 100/200 步推理仍有优势，但在 10 步推理下除多样性外与 DRaFT-1 差距基本消失（Appendix G.6）。
5. **代码与论文模型不一致**：公开仓针对 SD 1.5（DDIM `η=1`），复用前注意与 Flow Matching 线性插值公式的调度转换。

## 工程实践

- **关键超参（论文 Appendix G）**：`K=40`、Adam `lr=2e-5`（`β_1=0.95, β_2=0.999`）、`bfloat16`、每次仅对 20 个步（前 75% 随机 10 步 + 最后 25% 全部 10 步）反传损失、`LCT = 1.6 × λ²`。
- **CFG 三种接入对比（`microsoft/soc-fine-tuning-sd` README）**：仅轨迹采样开 CFG 经验效果最佳但有理论失配；全不开 CFG 理论严格但样本质量一般；全流程开 CFG 理论上严格倾斜 CFG 分布，但精简伴随 ODE 容易范数爆炸。

## 与其他工作对比

| 维度 | DRaFT-1 / ReFL | Continuous / Discrete Adjoint | Adjoint Matching |
|---|---|---|---|
| 理论最优分布 | 无保证 | `p_base exp(r)`（有 memoryless 时） | `p_base exp(r)` |
| 反向 VJP 依赖 | 受控模型 | 受控模型（+ 反馈控制 Jacobian） | **仅参考模型 `v_base`** |
| 每迭代耗时（2×A100） | 更快（无完整伴随） | 204 s / 152 s | 156 s |
| 稳定性与多样性 | 依赖早停，多样性低（27.4–32.7） | 梯度大、易失稳 | 稳定且保持多样性（37.2–43.1） |

## 局限与风险

- **串行 VJP 计算成本**：仍需沿采样轨迹反向逐步通过参考模型做 VJP，步数增加时串行开销线性增长。
- **奖励可微要求**：终端边界依赖 `∇r(X̂_1)`，对不可微/黑箱奖励需结合代理奖励模型或 Critic 网络（如 [QAM](./paper-qam.md)）。
- **少步推理收益收缩**：若部署端只做 10 步以下采样，相对 DRaFT-1 的质量优势显著收窄。
- **CFG 失配**：`README` 证实全 CFG 版精简伴随易范数爆炸，实用配置存在理论–工程折中。

## 关联页面

- [Flow Matching for Generative Modeling](./paper-flow-matching-generative-modeling.md)
- [Q-learning with Adjoint Matching (QAM)](./paper-qam.md)
- [VGG-Flow](./paper-vgg-flow.md)
- [最优控制视角下的流策略优化全景](../queries/flow-policy-optimal-control-map.md)
- [流匹配与具身策略](../concepts/flow-matching-embodied-policy.md)
- [反向传播（Backpropagation）](../concepts/backpropagation.md)
- [强化学习](../methods/reinforcement-learning.md)
- [Diffusion Policy](../methods/diffusion-policy.md)
- [扩散与流匹配策略纵深路线](../../roadmap/depth-robotics-diffusion-dit-flow.md)

## 参考来源

- [Adjoint Matching 论文归档（arXiv:2409.08861v5）](../../sources/papers/adjoint_matching_arxiv_2409_08861.md)
- [microsoft/soc-fine-tuning-sd 仓库归档](../../sources/repos/soc-fine-tuning-sd.md)
- [TJU强化学习实验室公众号解读（2026-12-14）](../../sources/blogs/wechat_tju_rl_lab_flow_policy_optimal_control_2026-12-14.md)

## 推荐继续阅读

- [arXiv:2409.08861v5 原文 HTML](https://arxiv.org/html/2409.08861v5)
- [OpenReview: xQBRrtQM8u](https://openreview.net/forum?id=xQBRrtQM8u)
- [官方 SD 1.5 实现（microsoft/soc-fine-tuning-sd）](https://github.com/microsoft/soc-fine-tuning-sd)
