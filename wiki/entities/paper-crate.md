---
type: entity
title: "CRATE：稀疏率缩减白盒 Transformer"
project_id: crate-2023
arxiv: "2306.01129"
code: https://github.com/Ma-Lab-Berkeley/CRATE
code_scope: model/crate.py
project_distinction: NeurIPS 2023 classification architecture; separate later CPAL segmentation, MAE and extended overview.
tags: [paper, transformer, representation-learning, sparse-coding, vision, berkeley, ttic, jhu]
status: complete
updated: 2026-12-24
summary: "将编码率缩减与字典稀疏编码交替近似优化展开为共享 QKV 的 MSSA 与一步 ISTA；分类训练仍用交叉熵，结果接近而非全面超过 ViT。"
related:
  - ./paper-mcr2.md
  - ../concepts/vision-transformer.md
  - ../methods/visual-representation-learning.md
  - ../methods/unified-multimodal-tokens.md
original:
  - ../../sources/papers/crate-2023.md
sources:
  - ../../sources/papers/crate-2023.md
  - ../../sources/repos/crate.md
---

# CRATE（Coding RAte reduction TransformEr，编码率缩减 Transformer）

## 一句话定义

CRATE 把一层 Transformer 看成对当前 token 表征的两个近似优化步骤：先按学习到的子空间压缩相关 token，再通过字典和阈值生成更稀疏的表示。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CRATE | Coding RAte reduction TransformEr | 基于稀疏编码率缩减的白盒网络 |
| MCR² | Maximal Coding Rate Reduction | 编码率差的前作理论 |
| MSSA | Multi-Head Subspace Self-Attention | 共享 Q/K/V 子空间投影的压缩算子 |
| ISTA | Iterative Shrinkage-Thresholding Algorithm | 稀疏字典优化的一次近端步 |
| QKV | Query, Key, Value | 此网络三者共享同一投影 |
| ViT | Vision Transformer | 图像分类的传统 Transformer 对照 |
| CLS | Classification Token | 聚合图像信息、用于分类头的 token |
| CE | Cross-Entropy | 实际分类训练目标 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 论文 | White-Box Transformers via Sparse Rate Reduction |
| 作者 | Yaodong Yu、Sam Buchanan、Druv Pai、Tianzhe Chu、Ziyang Wu、Shengbang Tong、Benjamin D. Haeffele、Yi Ma |
| 机构 | 加州大学伯克利分校（UC Berkeley）、丰田芝加哥技术研究院（TTIC）、约翰斯·霍普金斯大学（Johns Hopkins University） |
| 发表 | NeurIPS 2023, Vol. 36; arXiv:2306.01129 |
| 代码 | [Ma-Lab-Berkeley/CRATE](https://github.com/Ma-Lab-Berkeley/CRATE) 中 model/crate.py |
| 输入/输出 | 图像 patch 序列，内部 token B×N×d；会议分类模型输出类别 logits |

## 为什么重要

常规注意力与 MLP 的作用往往由实验解释，而 CRATE 先给一个信息论导向的目标，再设计层算子。这让工程师可以量化每一层压缩率、稀疏性与下游效果的关系。它提供可解释的结构设计方式，不意味着所有常规 Transformer 已被完整严格解释。

## 核心原理

参考 [MCR²](paper-mcr2.md)，令同一输入的 token 矩阵 Z∈R^(d×N)，K 个局部子空间基 Uₖ∈R^(d×p)。会议版式 7–8：

$$R(Z)=\tfrac12\log\det(I+\tfrac{d}{N\epsilon^2}Z^\top Z),\quad R^c(Z;U)=\tfrac12\sum_k\log\det(I+\tfrac p{N\epsilon^2}(U_k^\top Z)^\top(U_k^\top Z)).$$

目标是增大 R−Rc−λ||Z||₀：整体保留多样信息，局部表示可压缩，全局坐标尽可能稀疏。Rc 不再要求 MCR² 的类别 membership 矩阵，而是对每个子空间投影后的 token 集估计率。

1. **MSSA**：压缩项精确梯度含逆矩阵；在单位列范数、子空间近似不相干、token 近落在并集等条件下，用 Neumann 展开和 softmax 近似，得到每个 head 共享 Q=K=V 投影，对相似 token 作聚合。同一输入可有多种局部结构。单 token 的 Tweedie 去噪解释还依赖高斯混合、低噪声与权重条件，不能推广为任意序列的精确最优去噪。
2. **ISTA**：在近正交字典 D 上稀疏重编码，近似保持 R；用 L1 放松 L0，并加非负约束，一步负梯度与 ReLU 阈值。附录 A.3 给出单位列、正交等条件下可替代的 majorization-minimization 稀疏步；主文近似并非全局最优证明。
3. **展开与训练**：每层的子空间和字典都不同；前向是压缩/稀疏的近似更新，后向用分类损失学习各层矩阵。官方实装 MSSA 的输出独立投影 W 是简化版本（附录式 115），并未绑定理论 Uₖ，也没有硬约束保证字典正交。

## 流程总览

```mermaid
flowchart LR
    I["RGB 图像"] --> Tok["Patch + CLS + 位置嵌入"]
    Tok --> A["MSSA 子空间共享 QKV"]
    A --> S["ISTA 字典稀疏步"]
    S -->|多层堆叠| A
    S --> C["CLS pooling 与线性分类头"]
    C --> O["类别 logits"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant T as main.py
    participant L as ImageFolder DataLoader
    participant M as CRATE.forward
    participant A as Attention
    participant F as FeedForward
    participant O as Optimizer
    T->>L: 读取训练与验证图像
    L-->>M: batch images
    M->>M: patch embedding + CLS + position
    loop transformer layers
        M->>A: PreNorm token
        A-->>M: shared-qkv attention and output projection
        M->>F: PreNorm residual
        F-->>M: dictionary gradient plus ReLU
    end
    M-->>T: classifier logits
    T->>O: label-smoothed CE backward and step
    T->>T: validate top1 top5 and save
```

实际路径 [官方源码](../../sources/repos/crate.md)：图像 224×224、patch16、N=197（含 CLS），Base d768、12 heads、12 层；共享投影 w 的形状 B×12×197×64。MSSA 做 QKV 同投影、softmax 与独立输出线性层；ISTA 权重 d×d、步长/阈值默认 0.1。不是视觉输入直接生成机器人关节目标。

## 实验与评测

| ImageNet-1K 训练，Table 1 | 参数量 | Top-1 |
|---|---:|---:|
| CRATE-T | 6.09M | 66.7% |
| CRATE-S | 13.12M | 69.2% |
| CRATE-B | 22.80M | 70.8% |
| CRATE-L | 77.64M | 71.3% |
| ViT-T | 5.72M | 71.5% |
| ViT-S | 22.05M | 72.4% |

Base 主文段落写 22.08M，但表 1/5 是 22.80M，以表口径列示。ImageNet-21K 后微调 ImageNet-1K（Table 5）CRATE-B 80.2%、ViT-B 83.9%（86M）；参数明显少不等于准确率更高。官方每层 Rc/非零比例在大多数层下降，最后分类层可能反弹；未训练模型未表现出同等趋势。作者 Base 1K 训练约 240s/epoch ×150，使用 16 A100 40GB，不是单卡 RTX3070 的训练计时。

## 与其他工作对比

| 比较 | MCR² (2020) | CRATE (2023) | ViT |
|---|---|---|---|
| 目标 | 数据整体/分组率差 | token 整体、投影率差及坐标稀疏 | 下游损失学习表示 |
| 表征模型 | 类内低维子空间结构 | 每层学习的子空间与稀疏字典 | 通用 self-attention / MLP |
| 实际训练 | 直接 MCR² 损失 | CE 分类训练；层设计由率差导出 | CE 等 |
| 原文验证 | 分类/聚类 | ImageNet、转移、逐层诊断 | 图像分类等 |

消融 Table 3：默认 Base 70.8%，直接采用理论 MSSA 63.3%，附录式 92 代替 ISTA 68.6%；理论约束加强不必然使性能更优。Table 4 非负 ReLU 70.8%，另一套 signed threshold λ=10 为 67.6%；不同超参，非普遍激活函数证明。

## 工程实践

- [官方仓](https://github.com/Ma-Lab-Berkeley/CRATE) 含 main.py / finetune.py 及 hooks 监测。README 有 Small 预训练权重链接，Tiny/Base/Large 标 TODO；未下载验证。其 MAE/segmentation 与长篇综述是后续独立成果，不能归入本篇。
- 若在机器人视觉栈测试，应固定输入尺寸/patch、真实视角、冻结/微调方式，分别记录各层投影编码率、稀疏比例、分类探针、几何误差和端到端 latency。论文没有机器人数据或闭环验证，按独立工程实验。
- 编码率监控是数学指标，不能替代真实压缩字节数和硬件时延；普通稠密 Torch matmul 不会单凭激活含零就自动使用稀疏硬件加速。

## 结论

**CRATE 的核心贡献是把表征学习原则映射成可核查的层结构，而不是声称普通 Transformer 所有能力都已经有严格证明。**

1. 同一投影承担 Q/K/V，局部压缩与全局稀疏是不同目标。
2. 反传仍决定各层参数，且实际 CE 训练与理论目标展开要区分。
3. 消融表明精确理论形式在该设定中未必性能最好。
4. 机器人任务若要采用，需以独立几何及闭环指标验证。

## 局限与风险

近似推导依赖数据结构假设与正交/小噪声条件，不能据此断言每层严格最大化同一全局目标。会议版无机器人任务、3D 重建或控制器频率，不能把后续自动编码、分割演示以及其他项目成果归给本篇。

## 关联页面

- [MCR²](paper-mcr2.md) — CRATE 原文引文 [46] 指向的直接理论前作。
- [视觉 Transformer](../concepts/vision-transformer.md) — 分类骨干对照。
- [视觉表征学习](../methods/visual-representation-learning.md) — 逐层表征诊断及下游验证。
- [统一多模态 Token](../methods/unified-multimodal-tokens.md) — 后续迁移阅读入口，非本篇多模态机器人验证。

## 参考来源

- [NeurIPS 2023 PDF 及附录](../../sources/papers/crate-2023.md)
- [官方仓与源码核查](../../sources/repos/crate.md)

## 推荐继续阅读

- [MCR² NeurIPS 2020 论文](https://papers.nips.cc/paper/2020/hash/6ad4174eba19ecb5fed17411a34ff5e6-Abstract.html)
- [CRATE NeurIPS 2023 论文](https://papers.nips.cc/paper_files/paper/2023/hash/1e118ba9ee76c20df728b42a35fb4704-Abstract-Conference.html)
