# Adjoint Matching: Fine-tuning Flow and Diffusion Generative Models with Memoryless Stochastic Optimal Control（arXiv:2409.08861）

> 来源归档

- **标题：** Adjoint Matching: Fine-tuning Flow and Diffusion Generative Models with Memoryless Stochastic Optimal Control
- **作者：** Carles Domingo-Enrich, Michal Drozdzal, Brian Karrer, Ricky T. Q. Chen
- **机构：** Meta AI FAIR（FAIR, Meta）
- **会议 / 年份：** ICLR 2025（OpenReview: <https://openreview.net/forum?id=xQBRrtQM8u>）
- **arXiv：** <https://arxiv.org/abs/2409.08861> · HTML v5：<https://arxiv.org/html/2409.08861v5>
- **代码：** <https://github.com/microsoft/soc-fine-tuning-sd>（MIT；作者后续于 Microsoft Research 发布的 SD 1.5 实现）
- **版本：** arXiv:2409.08861v5（2025-01-07；v1 提交于 2024-09-13）
- **类型：** paper
- **入库日期：** 2026-12-28
- **核对范围：** 通读 `arXiv:2409.08861v5` HTML 全文（§1–§8、Table 2、Appendix G.1–G.6）及官方仓库 `microsoft/soc-fine-tuning-sd` 的 `README.md`、`src/train.py`、`src/trainers/am_trainer.py`；未重跑文生图微调训练。
- **通读：** 已完成

## 核心摘录

1. **初始值函数偏差与 memoryless 噪声调度（§4.2–4.3）：** 在奖励微调 `p*(x) ∝ p_base(x) exp(r(x))` 的随机最优控制（SOC）建模中，若起点噪声 X_0 与终点样本 X_1 相关，路径最优解会连带偏移起点分布而非仅倾斜终点。采用 memoryless 噪声调度（使 `X_0 ⊥ X_1`；对线性流 `α_t=t, β_t=1-t` 即 `σ(t) = √(2(1-t)/t)`，对应扩散中 DDPM / DDIM `η ≥ 1`）可消除该偏差并严格收敛到目标倾斜分布。
2. **精简伴随与 Adjoint Matching 损失（§5.2）：** 标准连续伴随（PMP）依赖受控漂移 `f_θ` 的 Jacobian 且与直接 BPTT 等价，数值上易失稳。AM 证明最优处反馈控制项的条件均值为零，删去该项得到仅依赖参考漂移的 **lean adjoint（精简伴随）**，把 SOC 化为逐步最小二乘回归；其期望回归在正则条件下唯一驻点仍为最优控制 `u*`。
3. **关键工程技巧（Appendix G.1–G.3）：**
   - 离散化步长 `h = 1/K`（K=40），将扩散系数偏置为 `σ(t) = √(2(1-t+h)/(t+h))` 避免 `t=0` 除零与 `t≈1` 控制趋零；
   - 末步使用无噪基础 ODE 更新 `X̂_1` 再算奖励梯度，消除末步噪声对终端梯度的污染；
   - 子采样梯度时间步 `𝒦`（前 75% 随采 10 步 + 固定后 25% 全部 10 步）；
   - 损失裁剪阈值 `LCT = 1.6 × λ²`（防止 `t≈0` 处指数放大的伴随信号淹没末段信号）。
4. **实验结果与计算开销（Table 2、Appendix G.5，ImageReward 微调、3 runs、40k train / 1k test prompts，2×A100 80GB，batch=40）：** ODE 采样（`σ=0`）下，AM（`λ=12500`）取得 ClipScore 31.65、PickScore 19.76、HPS v2 24.49、DreamSim Diversity 37.24（Base：28.32 / 18.15 / 17.89 / 56.53；DRaFT-1：30.95 / 19.37 / 24.37 / 27.39；Cont. Adjoint：29.49 / 18.98 / 21.34 / 48.41）。每迭代墙钟时间：AM 156 s、Discrete Adjoint 152 s、Continuous Adjoint 204 s。
5. **采样步数边界（Appendix G.6）：** 40 步微调模型在 100/200 步推理时指标持平且略优于 DRaFT-1；但在 10 步推理时除多样性外与 DRaFT-1 差距消失。
6. **开源实现边界：** `microsoft/soc-fine-tuning-sd` 实现面向 Stable Diffusion 1.5（`SOCDDIMScheduler` + `AMTrainer`/`BufferAMTrainer`），而非论文 Table 2 所用 Meta 内部授权数据训练的 latent Flow Matching 模型。

## 对 wiki 的映射

- [Adjoint Matching 实体页](../../wiki/entities/paper-adjoint-matching.md)
- [最优控制视角下的流策略优化全景](../../wiki/queries/flow-policy-optimal-control-map.md)
- [microsoft/soc-fine-tuning-sd 仓库归档](../repos/soc-fine-tuning-sd.md)
- [触发公众号解读](../blogs/wechat_tju_rl_lab_flow_policy_optimal_control_2026-12-14.md)
