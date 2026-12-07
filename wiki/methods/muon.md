---
type: method
tags: [deep-learning, optimization, muon, orthogonalization, llm-training, transformer, moonshot]
status: complete
updated: 2026-12-07
summary: "Muon 对隐藏层 2D 权重先做 SGD-momentum，再用 Newton–Schulz 迭代近似正交化更新方向；原始提出为博客+代码，Moonshot 在 arXiv:2502.16982 证明其可扩展至 Billion-scale LLM 并约 2× 计算效率。"
related:
  - ./adamw.md
  - ./sgd-momentum.md
  - ./lion.md
  - ../comparisons/deep-learning-optimizers.md
  - ../entities/paper-muon-scalable-llm-training.md
  - ../entities/kimi-k3.md
  - ../entities/karpathy-autoresearch.md
  - ../concepts/transformer.md
  - ../concepts/deep-learning-foundations.md
  - ../concepts/feature-space-gradient-descent.md
  - ../entities/paper-looptitan.md
sources:
  - ../../sources/blogs/muon_keller_jordan_2024.md
  - ../../sources/blogs/kexue_fm_momentum_feature_gradient_descent_11875.md
  - ../../sources/papers/muon_optimizer_primary_refs.md
  - ../../sources/repos/kellerjordan-muon.md
original:
  - ../../sources/blogs/muon_keller_jordan_2024.md
  - ../../sources/repos/kellerjordan-muon.md
  - ../../sources/papers/muon_optimizer_primary_refs.md
---

# Muon（MomentUm Orthogonalized by Newton–Schulz）

**Muon** 是面向神经网络 **隐藏层 2D 权重矩阵** 的优化器：对 SGD-momentum 产生的更新矩阵 $G$，用 **Newton–Schulz 迭代**（`newtonschulz5`）做**近似正交化**后再施加到参数。标量/向量参数、输入输出层仍用 [AdamW](./adamw.md)。Muon **最初由 Keller Jordan 等技术博客提出（2024-12）**，而非 arXiv 论文；规模化验证见 Moonshot AI 的 [Muon is Scalable for LLM Training](../entities/paper-muon-scalable-llm-training.md)（arXiv:2502.16982），在 Kimi / Moonlight 训练中广泛使用。

## 一句话定义

> 隐藏层矩阵更新先积动量、再正交化——用 Newton–Schulz 把梯度方向拉成近似正交矩阵，放大稀有学习方向，在 LLM 预训练中可比 AdamW 更省算力。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Muon | MomentUm Orthogonalized by Newton–Schulz | Keller Jordan 等 2024 博客提出 |
| NS | Newton–Schulz iteration | 矩阵正交化的快速迭代，替代完整 SVD |
| SVD | Singular Value Decomposition | 奇异值分解；Muon 用 NS 近似 $UV^\top$ |
| WD | Weight Decay | 解耦权重衰减；LLM 规模化训练的关键配套 |
| LLM | Large Language Model | Muon 在 Billion-scale 预训练上验证 |
| MoE | Mixture of Experts | Moonlight 16B 采用 MoE 架构 |
| AdamW | Adam with decoupled Weight decay | 与 Muon 混用的标准优化器（非矩阵参数） |

## 为什么重要

- **首发形态特殊：** 社区引用与 GitHub Citation 指向 [Keller Jordan 博客](https://kellerjordan.github.io/posts/muon/)，说明 Muon 是 **博客 + 开源实现** 驱动的优化器，而非传统论文首发路线。
- **LLM 训练新选项：** Moonshot 在 arXiv:2502.16982 用 scaling law 证明相对 [AdamW](./adamw.md) 约 **2× 计算效率**；Moonlight 3B/16B MoE 成为公开标杆；旗舰 [Kimi K3](../entities/kimi-k3.md)（**2026-07-27** 已开放权重与技术报告）进一步采用 **Per-Head Muon**（按注意力头独立正交化更新）。
- **Speedrun 生态：** NanoGPT / Modded-NanoGPT、[karpathy/autoresearch](../entities/karpathy-autoresearch.md) 等将 Muon+AdamW 作为默认配方。
- **理论逐渐清晰：** 谱范数约束（arXiv:2506.15054）、Momentum 作谱滤波（arXiv:2606.03899）、Newton 推导（arXiv:2604.01472）解释「为何先 momentum 再正交化」；[Feature-Space Gradient Descent](../concepts/feature-space-gradient-descent.md) 把 Muon 置于「逼近特征层梯度下降」框架，各向同性时 Newton-Muon 退化为 Muon。

## 核心原理

### 1. 矩阵正交化目标与奇异值谱直觉

对隐藏层 2D 权重矩阵 $W \in \mathbb{R}^{A \times B}$，传统 SGD-momentum 与 [AdamW](./adamw.md) 产生的更新矩阵往往**条件数极高、近似低秩**，少数主导方向吞没其余更新方向。Muon 将动量矩阵 $G$ 替换为 Frobenius 范数意义下最近的半正交矩阵：

$$
\mathrm{Ortho}(G) = \arg\min_O \left\{ \|O - G\|_F : O^\top O = I \text{ 或 } OO^\top = I \right\} = UV^\top \quad (G = USV^\top)
$$

Moonshot 在 `arXiv:2502.16982`（§3.4）对 1.2T tokens 检查点测算权重矩阵的 SVD 熵，发现超过 90% 的权重矩阵在 Muon 训练下具有比 AdamW 更高的奇异值熵（在 MoE 路由权重上差异尤为显著），印证正交化能提升稀有方向的更新占比。

### 2. 五次 Newton–Schulz 迭代与系数设计

为避免完整 SVD 过慢、以及 coupled Newton 迭代必须用 `float32` 才数值稳定的开销，Muon 采用可在 **`bfloat16`** 下稳定运行的五次 Newton–Schulz（NS）矩阵迭代：

1. **谱半径归一化：** 先令 $X_0 = G / (\|G\|_F + \epsilon)$（若行数大于列数则先转置以在较小维做乘法），保证初始奇异值落在 $[0, 1]$；
2. **多项式压缩：** 每步执行 $X_{k+1} = aX_k + b(X_k X_k^\top)X_k + c(X_k X_k^\top)^2 X_k$，等价于将奇异值矩阵 $S$ 逐元素映射为 $\varphi^N(S)$，其中 $\varphi(x) = ax + bx^3 + cx^5$；
3. **调优系数：** 相比基准系数 $(2, -1.5, 0.5)$，原博客通过约束优化最大化原点斜率 $\varphi'(0)=a$ 并放宽稳态区间至 $[0.7, 1.3]$，得到 $(a, b, c) = (3.4445, -4.7750, 2.0315)$。在 `KellerJordan/Muon` 实现中，5 步迭代近似输出 $US'V^\top$（$S'_{ii} \sim \mathrm{Uniform}(0.5, 1.5)$），经验上与精确 $UV^\top$ 对训练曲线无损。

### 3. 计算开销与先验方法联系

- **极低额外 FLOPs：** 对 $n \times m$（$m \le n$）矩阵，单步 NS 至多消耗 $6nm^2$ FLOPs；相对单步前反向 $6nmB$（$B$ 为每步 token 批大小），$T$ 步 NS 的相对算力开销上界为 $Tm / B$（NanoGPT speedrun 中 $5 \times 768 / 524288 \approx 0.7\%$；Llama 405B 口径 $5 \times 16384 / 16\text{M} \approx 0.5\%$），典型 LLM 训练低于 1%。
- **与 Shampoo / Orthogonal-SGDM 的关系：** 去掉预条件累积后的无记忆 Shampoo 更新 $(G_t G_t^\top)^{-1/4} G_t (G_t^\top G_t)^{-1/4}$ 即等于 $UV^\top$；在此之前加入动量并用 NS 替代逆四次方根即得 Muon。与先 SVD 正交再做动量的 Orthogonal-SGDM 相比，Muon **先做动量滤波再正交化**，在实证与谱滤波理论（arXiv:2606.03899）上均更优。
- **更新 RMS 尺度性质（Lemma 1）：** 对形状为 $[A, B]$ 的满秩矩阵，未经缩放的正交化更新理论 RMS 为 $1/\sqrt{\max(A, B)}$，成为大规模训练时需按参数形状重标定的数学根源。

## 主要技术路线

### 1. 更新流程

```mermaid
flowchart LR
  g[梯度 g_t] --> mom[SGD Momentum]
  mom --> G[更新矩阵 G]
  G --> ns[Newton–Schulz 正交化]
  ns --> upd[参数更新 ΔW]
  upd --> W[隐藏层权重 W]
```

对 2D 权重 $W$：

1. 累积 momentum 得矩阵 $G$（同 SGD-momentum）；
2. `newtonschulz5(G)`：bfloat16 下迭代约 5 步，近似 $\mathrm{Ortho}(G) \approx UV^\top$（$G=USV^\top$）；
3. $W \leftarrow W - \eta \cdot \mathrm{Ortho}(G)$（配合 WD 与 per-parameter scale）。

**4D 卷积权重** 可将后三维展平为矩阵后套用 Muon。

### 2. 参数分工（混合优化）

| 参数类型 | 推荐优化器 |
|----------|-----------|
| 隐藏层 2D 权重（Linear、Attention QKV 等） | **Muon** |
| 标量、偏置、LayerNorm、Embedding | **AdamW** |
| 输入/输出层 | **AdamW** |

[karpathy/autoresearch](../entities/karpathy-autoresearch.md) 的 `train.py` 即采用此 **Muon + AdamW** 双优化器模式。

### 3. LLM 规模化与分布式技巧（arXiv:2502.16982）

- **解耦 Weight Decay：** 无 WD 时长训阶段权重与层输出 RMS 会持续漂移超出 `bfloat16` 高精度区间；Moonshot 在 800M / 100B tokens 实验验证解耦衰减 $W_t = W_{t-1} - \eta_t (O_t + \lambda W_{t-1})$ 是过训区间超越 AdamW 的关键。
- **Per-parameter Update Scale（对齐 AdamW RMS）：** 依据 Lemma 1（满秩矩阵更新 RMS 为 $1/\sqrt{\max(A, B)}$），Moonshot 按参数形状将更新放缩为 $0.2 \cdot O_t \cdot \sqrt{\max(A, B)}$，把更新 RMS 对齐到 AdamW 常见的 $0.2\text{–}0.4$ 区间，从而**直接复用 AdamW 调好的学习率与 WD**（官方 `muon.py` 则使用宽高比缩放 $\sqrt{\max(1, m/n)}$）。
- **ZeRO-1 分布式 Muon：** 由于 NS 需要完整梯度矩阵，Moonshot 在 DP 组内先对分片梯度与动量更新，再以 `bf16` 执行 `DP Gather` 拼出完整矩阵做 NS 迭代并只保留本地分片更新参数；仅存 1 份动量状态（内存为分布式 AdamW 的一半），通信量仅为分布式 AdamW 的 $(1, 1.25]\times$。

### 4. 理论视角（简表）

| 论文 | 核心洞见 |
|------|----------|
| arXiv:2506.15054 | Muon 隐式在 **谱范数约束** 下优化，限制权重最大奇异值增长 |
| arXiv:2606.03899 | Momentum = **去噪谱滤波**；须 **先 momentum、后正交化** |
| arXiv:2604.01472 | Muon ≈ 矩阵空间 **Newton 方法** 近似；Newton-Muon 为显式推广 |
| kexue.fm/11875 | 动量 = 在线回归解 $Z^{-1}M$；Newton-Muon = `msign(Z^{-1}M)`；引出 DeltaMomentum |

### 5. 特征层视角（Newton-Muon / DeltaMomentum）

对线性层 $Y=XW$，理想更新是特征梯度 $\partial L/\partial Y$，但只能改 $W$。令 $W\leftarrow W-\eta\Phi$ 使 $X\Phi\approx \partial L/\partial Y$，解 $(X^\top X+\lambda I)^{-1}G$；对 $X^\top X$ 与 $G$ 做 EMA 得 **预条件动量** $Z^{-1}M$：

- **Newton-Muon：** $W\leftarrow W-\eta\,\mathrm{msign}(Z^{-1}M)$（Speedrun 上常优于 Muon；代码 [zhehangdu/Newton-Muon](https://github.com/zhehangdu/Newton-Muon)）
- **DeltaMomentum（arXiv:2608.19491）：** 对内层回归目标用梯度下降迭代 $\Phi$，**免矩阵求逆**
- **退化关系：** 输入各向同性时 $Z\approx \sigma^2 I$，或 $\lambda\to\infty$，均退化为标准 Muon

详见 [Feature-Space Gradient Descent](../concepts/feature-space-gradient-descent.md) 与 [kexue.fm/11875 解读](../../sources/blogs/kexue_fm_momentum_feature_gradient_descent_11875.md)。

## 源码运行时序图

入口：安装 `pip install git+https://github.com/KellerJordan/Muon` 后，在训练脚本中通过 `from muon import MuonWithAuxAdam` 构造 `MuonWithAuxAdam(param_groups)` 并于每步调用 `optimizer.step()`（单卡无需分布式通信时使用 `SingleDeviceMuonWithAuxAdam` 或 `SingleDeviceMuon`）。

```mermaid
sequenceDiagram
  autonumber
  participant Train as 训练脚本
  participant MuonOpt as muon.py MuonWithAuxAdam
  participant MuonFn as muon.py muon_update
  participant NS as muon.py zeropower_via_newtonschulz5
  participant Dist as torch.distributed
  participant AdamFn as muon.py adam_update

  Train->>MuonOpt: 按参数维度拆分 param_groups 并初始化优化器
  Train->>MuonOpt: 反向传播后调用 optimizer.step
  loop 遍历 self.param_groups
    alt group 为 use_muon 且启用分布式
      MuonOpt->>MuonFn: 按 rank 取分片参数传入 p.grad 与 momentum_buffer
      MuonFn->>MuonFn: 动量 lerp_ 更新并在 4D 权重时展平为 2D
      MuonFn->>NS: 转 bfloat16 归一化后执行 5 步五次 Newton-Schulz 迭代
      NS-->>MuonFn: 返回近似正交矩阵并按矩阵高宽比缩放
      MuonFn-->>MuonOpt: 返回正交化更新矩阵 update
      MuonOpt->>MuonOpt: 执行解耦 weight_decay 并按 lr 更新参数 p
      MuonOpt->>Dist: 调用 dist.all_gather 同步各卡分片参数
    else use_muon 为 False 的标量与首尾层参数
      MuonOpt->>AdamFn: 传入 exp_avg、exp_avg_sq 与步数 step
      AdamFn-->>MuonOpt: 返回一二阶矩偏置校正后的更新量
      MuonOpt->>MuonOpt: 执行解耦 weight_decay 并按 lr 更新参数 p
    end
  end
```

图依据：`KellerJordan/Muon@f98f1ca`（2026-12-07 核对），通读 `README.md`、`setup.py` 与 `muon.py`（含 `Muon`、`SingleDeviceMuon`、`MuonWithAuxAdam`、`SingleDeviceMuonWithAuxAdam` 及 `muon_update` / `zeropower_via_newtonschulz5` / `adam_update`）；本仓为纯优化器库未附带训练数据与权重，本次仅作源码静态通读，未实际运行训练脚本。

## 工程实践

| 场景 | 建议 |
|------|------|
| LLM 预训练（≥1B） | 采用 `arXiv:2502.16982` 配方（解耦 WD + $0.2\sqrt{\max(A, B)}$ 缩放 + ZeRO-1 `bf16` DP gather） |
| NanoGPT / speedrun | [KellerJordan/Muon](https://github.com/KellerJordan/Muon) 的 `MuonWithAuxAdam` / `SingleDeviceMuonWithAuxAdam` |
| 机器人 VLA 微调 | 仍以 AdamW 为主；Muon 强证据集中在 **预训练**（`arXiv:2502.16982` §3.5 亦显示跨优化器 SFT 增益有限） |
| 从零复现 | 博客 `newtonschulz5` + 论文 WD/scale 细节缺一不可 |

### 默认超参与调参要点（基于 `muon.py` 与原博客）

- **默认配置：** 官方 `KellerJordan/Muon` 默认 `momentum=0.95`、`nesterov=True`、`ns_steps=5`、`lr=0.02`（辅助 AdamW 组默认 `lr=3e-4`, `betas=(0.9, 0.95)`, `eps=1e-10`）；原博客实证 Nesterov 动量稳定优于普通 SGD-momentum。
- **Q/K/V 拆分：** 在 Transformer 注意力层中，将 Q、K、V 权重拆开各自做正交化，实证效果优于把合并的 QKV 矩阵整体正交化。
- **4D 卷积与首尾层隔离：** 4D 卷积核展平为 `(out_channels, -1)` 后可用 Muon，但首层卷积/Embedding 与最终输出头（LM head / 分类头）以及所有 1D 增益/偏置仍须交给 AdamW。

### 与 AdamW 选型对照

| 维度 | AdamW | Muon |
|------|-------|------|
| 适用参数 | 全部 | 主要 **2D 隐藏层**（与 AdamW 混用） |
| 二阶矩 / 状态内存 | 有（2 份状态：一阶 + 二阶矩） | 仅 1 份动量缓冲（分布式优化器内存减半） |
| LLM scaling law | 基线 | Compute-optimal 下约 **2×** FLOPs 效率（Moonshot） |
| 实现成熟度 | PyTorch 内置 | 第三方 / 论文开源实现（`KellerJordan/Muon`、Moonlight） |
| 理论完备度 | 成熟 | 快速发展中（2025–2026 多篇理论文） |

## 局限与风险

- **非万能替代 AdamW：** 仅针对隐藏层矩阵块，embedding、输出头与标量参数仍依赖 AdamW；混合优化增加 `param_groups` 拆分与调试复杂度。
- **预训练–微调优化器失配：** Moonshot 在 `arXiv:2502.16982`（§3.5 & §4）实测发现，用 AdamW 预训练的基座模型（如 Qwen2.5-7B）若改用 Muon 做 SFT 并无显著优势甚至在部分指标略逊于 Adam-SFT，跨优化器接续微调机制尚待研究。
- **正交化与分布式通信开销：** Newton–Schulz 虽快于 SVD（单步 LLM 训练 FLOPs 增幅 <1%），但在分布式 ZeRO-1 下仍需额外收集完整矩阵做正交化（Moonshot 通过 `bf16` DP gather 将总通信控制在 AdamW 的 $(1, 1.25]\times$）。
- **机器人栈证据少：** 当前强力结果集中在 **LLM 预训练** 与 speedrun；仿真 RL / 小 MLP 策略与小数据 IL 微调尚未大规模验证。
- **变体众多与耦合风险：** MONA、MuonEq、MiMuon、Newton-Muon、DeltaMomentum 等并存；其中 Newton-Muon / 预条件 SGDM 需在前向保存 $X^\top X$，使优化器与网络结构耦合、分布式实现更复杂。

## 关联页面

- [AdamW](./adamw.md) · [SGD Momentum](./sgd-momentum.md) · [Lion](./lion.md)
- [Deep Learning Optimizers 对比](../comparisons/deep-learning-optimizers.md)
- [Muon is Scalable for LLM Training（论文实体）](../entities/paper-muon-scalable-llm-training.md)
- [Kimi K3](../entities/kimi-k3.md) — Per-Head Muon 在 2.8T MoE 上的工程延续（技术报告 §2.5）
- [karpathy/autoresearch](../entities/karpathy-autoresearch.md)
- [Transformer](../concepts/transformer.md)
- [Feature-Space Gradient Descent](../concepts/feature-space-gradient-descent.md)
- [LoopTitan](../entities/paper-looptitan.md) — 循环 MoE 预算对齐对照（在 AdamW 与 Muon 下拆分残差缩放、网络形状与参数复用贡献）

## 参考来源

- [动量的新理解：逼近特征层面的梯度下降（kexue.fm/11875）](../../sources/blogs/kexue_fm_momentum_feature_gradient_descent_11875.md)
- [Muon 原始博客（Keller Jordan, 2024-12）](../../sources/blogs/muon_keller_jordan_2024.md)
- [Muon Optimizer 论文与理论文献摘录](../../sources/papers/muon_optimizer_primary_refs.md)
- [KellerJordan/Muon 仓库](../../sources/repos/kellerjordan-muon.md)

## 推荐继续阅读

- [Keller Jordan, Muon blog](https://kellerjordan.github.io/posts/muon/)
- [Muon is Scalable for LLM Training (arXiv:2502.16982)](https://arxiv.org/abs/2502.16982)
- [Muon Optimizes Under Spectral Norm Constraints (arXiv:2506.15054)](https://arxiv.org/abs/2506.15054)
- [Denoise First, Orthogonalize Later (arXiv:2606.03899)](https://arxiv.org/abs/2606.03899)
- [The Newton-Muon Optimizer (arXiv:2604.01472)](https://arxiv.org/abs/2604.01472)
