# Muon: An optimizer for hidden layers in neural networks

> 原始资料归档（ingest）

- **标题：** Muon: An optimizer for hidden layers in neural networks
- **类型：** blog（技术博客，**非 arXiv 论文**）
- **作者：** Keller Jordan、Yuchen Jin、Jeremy Bernstein 等
- **时间：** 2024 年 12 月
- **链接：** https://kellerjordan.github.io/posts/muon/
- **代码：** https://github.com/KellerJordan/Muon
- **入库日期：** 2026-07-14
- **一句话说明：** Muon 的**原始提出**与算法设计动机；GitHub Citation 亦指向本博客而非论文。
- **核对范围：** 已通读原博客全文（`https://kellerjordan.github.io/posts/muon/`，2024-12-08 发布，含 2025-07-12 增补 Stochastic spectral descent 小节，共 313 行抽取正文），核对算法定义、`newtonschulz5` 系数推导与调优、FLOP 开销分析、Shampoo / Orthogonal-SGDM 对比与实证注意事项。
- **通读：** 已完成

## 为什么值得保留

- Muon **并非**从 arXiv 论文首发，而是从 Keller Jordan 博客与开源实现进入社区；理解 Muon 必须从此处读起。
- 定义了 **MomentUm Orthogonalized by Newton-Schulz** 的完整更新规则与 `newtonschulz5` 实现。
- 记录了 NanoGPT speedrun、CIFAR-10 speedrun 等早期实证结果。

## 核心摘录

### 算法定义

Muon 面向神经网络 **隐藏层 2D 参数**（权重矩阵 $W$）：

1. 对梯度做 **SGD-momentum** 得到更新矩阵 $G$；
2. 对 $G$ 施加 **Newton–Schulz 迭代**（`newtonschulz5`，约 5 步）做**近似正交化**；
3. 将正交化后的矩阵作为参数更新方向。

标量/向量参数、输入输出层、以及 4D 卷积（展平后三维）应继续用 **AdamW** 等标准优化器；Muon 只负责隐藏层矩阵块。

### 正交化的含义

Newton–Schulz 迭代近似求解：

$$\mathrm{Ortho}(G) = \arg\min_O \{ \|O - G\|_F : O^\top O = I \text{ 或 } OO^\top = I \}$$

等价于对 $G=USV^\top$ 做 SVD 后取 $UV^\top$，但 **不用完整 SVD**（太慢），而用 bfloat16 友好的迭代。

### 设计动机（博客观点）

- Transformer 隐藏层梯度更新往往 **条件数极高、近似低秩**；正交化可放大「稀有方向」的学习幅度。
- 与 Bernstein & Newhouse (2024) 对 Shampoo 的分析、以及 Shampoo 的谱范数几何有联系：若去掉 Shampoo 的预条件累积，即 $(G_t G_t^\top)^{-1/4} G_t (G_t^\top G_t)^{-1/4} = UV^\top$；在正交化前加入动量即得 Muon 的概念原型。
- 拒绝完整 SVD（过慢）与 coupled Newton iteration（需至少 float32 才数值稳定，GPU 吞吐低），选用可在 `bfloat16` 下稳定运行的 Newton–Schulz 五次迭代。

### Newton–Schulz 系数调优与开销分析

- 设五次奇异值多项式 $\varphi(x) = ax + bx^3 + cx^5$，经 $N$ 步后得 $U\varphi^N(S)V^\top$；初始除以 $\|G\|_F$ 确保奇异值落在 $[0,1]$。
- 基准系数 $(2, -1.5, 0.5)$ 可收敛到 1；为减少步数（$T=5$），通过约束优化最大化原点斜率 $\varphi'(0)=a$ 且令 $\lim_{N\to\infty}\varphi^N(x)\in[0.7, 1.3]$，得到 $(a, b, c)=(3.4445, -4.7750, 2.0315)$（经验上 $\varepsilon\approx 0.3$ 不损害训练曲线）。
- 矩阵维度 $n\times m$（$m\le n$）时，单步 NS 约 $6nm^2$ FLOPs，相对前反向基线 $6nmB$ 的额外开销上界为 $Tm/B$（NanoGPT speedrun $m=768, B=524288\Rightarrow 0.7\%$；Llama 405B $m=16384, B=16\text{M}\Rightarrow 0.5\%$），典型 LLM 训练低于 1%。

### 实证注意事项与竞争任务评测观

- 输入 embedding 与最终分类头必须用 AdamW（embedding 差异与 modular norm 理论一致，输出头差异主要来自经验观察）。
- Nesterov 动量在所有测试中均略优于普通 SGD-momentum，成为官方实现默认项；Transformer 中将 Q、K、V 参数拆分后分别应用 Muon 优于合并 QKV 矩阵整体正交化。
- 与 Orthogonal-SGDM（Tuddenham et al., 2022）及更早的 Stochastic Spectral Descent / RMSspectral（Carlson et al., 2015/2016）对比：Muon 把动量置于正交化之前且用 NS 替代 SVD。
- 博客强调以**竞争训练任务（competitive task）**作为优化器评测标准，避免弱调参 AdamW 基线造成的虚假改进。

### 早期实证

- CIFAR-10 94% 精度：3.3 → 2.6 A100-秒。
- FineWeb NanoGPT speedrun val loss 3.28：**1.35×** 样本效率。
- 1.5B Transformer 达 GPT-2 XL HellaSwag 水平：Muon **10h** vs AdamW **13.3h**（8×H100）。

## 对 wiki 的映射

- [Muon（方法页）](../../wiki/methods/muon.md)
- [Deep Learning Optimizers 对比](../../wiki/comparisons/deep-learning-optimizers.md)
- [karpathy/autoresearch](../../wiki/entities/karpathy-autoresearch.md)（train.py 默认 Muon+AdamW）
