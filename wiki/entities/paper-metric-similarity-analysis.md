---
type: entity
tags: [paper, interpretability, representation-learning, riemannian-geometry, neurips]
status: complete
updated: 2026-12-12
project_id: metric-similarity-analysis-2603-28764
arxiv: "2603.28764"
venue: NeurIPS 2026
summary: "MSA 在同一输入流形上比较两网络的拉回度量，经广义特征值谱比量化局部各向异性的差异；可区分 rich/lazy、工作记忆动力学及扩散信息几何，不能判断绝对尺度或因果机制。"
related:
  - ../methods/visual-representation-learning.md
  - ../methods/diffusion-policy.md
sources:
  - ../../sources/papers/metric-similarity-analysis-arxiv-2603-28764.md
original:
  - ../../sources/papers/metric-similarity-analysis-arxiv-2603-28764.md
---

# 神经表征的几何感知相似度（MSA） / Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds

## 一句话定义

Metric Similarity Analysis 比较两个网络如何在**同一输入流形**上改变局部角度与不同方向的相对伸缩，而不是直接比较隐藏激活在外部空间里看上去像不像。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MSA | Metric Similarity Analysis | 对逐点谱比距离求加权平均 |
| SR | Spectral Ratio | 用广义特征值最小值与最大值之比度量局部差异 |
| SPD | Symmetric Positive Definite | 拉回度量与 Fisher 信息的可用矩阵条件 |
| CKA | Centered Kernel Alignment | 常用激活几何相似度对照 |
| RSA | Representational Similarity Analysis | 通过激活的成对相似度比较表征 |
| SSM | State-Space Model | 短期工作记忆实验对照模型之一 |

## 核心信息

- **原文：** [arXiv:2603.28764v2](https://arxiv.org/abs/2603.28764v2)；作者 N. Alex Cayco-Gajic、Arthur Pellegrino。
- **机构：** 巴黎高等师范学院、巴黎文理研究大学（École Normale Supérieure, PSL University）。
- **会议：** NeurIPS 2026 主会悉尼 Best Paper，见[主办方公告](https://blog.neurips.cc/2026/12/08/neurips-2026-best-paper-awards/)。

## 为什么重要

[视觉表征学习](../methods/visual-representation-learning.md)经常比较骨干的激活，然而卷起来的纸在三维空间的平直距离已变，纸面本身却没被拉伸。反过来，稠密激活点看起来接近，局部对应方向也可能被扭曲。这两种相似性回答的是不同问题。

## 核心原理

1. 固定可对应的输入点与局部坐标。对模型到目标隐藏层的映射求雅可比 $J$，拉回度量为 $G=J^\top J$；只有映射在该点满列秩时才是 SPD。
2. 同一点解 $G_1 v=\lambda G_2 v$，计算谱比距离 $1-\sqrt{\lambda_{\min}/\lambda_{\max}}$。共享坐标改写及各模型的外部正交变换不改变这个量；逐点整体缩放也不会改变它。
3. 沿输入流形以指定测度汇总距离，相似度为 $1-d_{\rm MSA}$。对统计模型，可比较同参数切片上的 Fisher–Rao 度量，来源为对数密度得分梯度外积的期望。

## 流程总览

```mermaid
flowchart LR
    Sample["相同输入流形上的对应采样点"] --> NetA["映射 1 的局部雅可比"]
    Sample --> NetB["映射 2 的局部雅可比"]
    NetA --> GramA["拉回度量 G1"]
    NetB --> GramB["拉回度量 G2"]
    GramA --> Eigen["广义特征值最小值与最大值"]
    GramB --> Eigen
    Eigen --> SR["逐点谱比距离"]
    SR --> Mean["按体积测度求积或采样平均"]
    Mean --> Score["距离与局部差异图"]
```

## 源码运行时序图

**不适用（未核实官方可运行实现）。** [附录 A2.1](https://arxiv.org/html/2603.28764v2#A2.SS1) 给出求积和蒙特卡洛伪代码，并说明拟发布 PyTorch/JAX 包；[作者项目介绍](https://sites.google.com/view/arthur-pellegrino/home)链接论文，未提供程序入口。本页完成的是论文阅读与推导核对，上图不是源码时序；不把第三方实现等同于论文实验代码。

## 工程实践

把扰动设计成有物理意义的低维切片，例如同一批场景绕两个已标定轴变化。报告切片参数、采样权重、秩与条件数，并同时画局部距离分布；对秩亏点单独报告处理方式，不能将正则化过的数字等同于原理论保证。把任务误差和激活相似度保留为对照；若迁移到[扩散策略](../methods/diffusion-policy.md)，先说明比较的是生成分布或隐藏层，而不是闭环机器人表现。

可先以两个二维线性映射验算实现。若对照度量为单位阵，比较度量为对角矩阵 $\operatorname{diag}(4,1)$，谱比距离应为 $1-\sqrt{1/4}=0.5$；改成 $4I$ 时应为零，即使长度尺度已经改变。这两个例子分别检查方向性伸缩和等比例缩放，并非论文实验的复现。

## 实验与评测

- **Rich / lazy 学习（图 5–6）：** 圆盘分类任务中，跨机制的 Procrustes 相似度很高；MSA 的跨机制相似度低于同机制跨种子水平。作者还用任务、初始化与学习机制构成层级对照。
- **工作记忆（图 7）：** 两角变量构成二维环面，拼接时间坐标后的三维拉回度量能够区分研究中的 RNN、SSM 架构和训练阶段。仅指该工作记忆任务，不是所有模型的架构签名。
- **StableDiffusionXL（图 9–10）：** 对四个基准文本嵌入做双线性插值得到二维参数切片；比较去噪时刻和引导强度下的 Fisher–Rao 几何。不是整个提示语空间，也没证明图像质量随相似度变化。

## 对比

CKA、RSA 适合只有激活样本的场景；MSA 补足同输入条件下的局部内在几何视角，而非替代全部激活、动力学或任务对照。不同采样测度甚至不同低维切片会产生不同分数，不宜在不同比较协议中直接排名。

## 局限与风险

在一维中，任意两张正度量在该点都只差正比例，谱比无法分辨。多维下零距离也只说明局部共形关系，不代表长度、动作增益、整套网络计算或因果机制一致。可微网络、流形对应输入和足够采样是实用前提；构造切片可能漏掉重要差异。

## 结论

MSA 把“表征点云像不像”拆成了“相同输入的局部方向结构怎样变化”这一可检验问题。

- 用多维且任务相关的切片，不把共形不变误读为一切动力学等价。
- 结合数据密度、秩和条件数看局部结果。
- 用独立任务指标判断比较结果是否与应用有关。

## 关联页面

- [视觉表征学习](../methods/visual-representation-learning.md)
- [扩散策略](../methods/diffusion-policy.md)

## 参考来源

- [论文与发布核查归档](../../sources/papers/metric-similarity-analysis-arxiv-2603-28764.md)

## 推荐继续阅读

- [原始论文：附录 A1–A3](https://arxiv.org/pdf/2603.28764v2)
