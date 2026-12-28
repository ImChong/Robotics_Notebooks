---
type: entity
project_id: flow-matching-generative-modeling
tags: [paper, flow-matching, generative-model, continuous-normalizing-flow, vla]
status: complete
updated: 2026-12-28
arxiv: "2210.02747"
venue: ICLR 2023
original: ../../sources/papers/lipman_flow_matching_arxiv_2210_02747.md
sources:
  - ../../sources/papers/lipman_flow_matching_arxiv_2210_02747.md
related:
  - ../concepts/flow-matching-embodied-policy.md
  - ../formalizations/probability-flow.md
  - ../methods/vla.md
  - ../methods/diffusion-policy.md
  - ./paper-smolvla.md
summary: "Lipman 等提出不必在训练损失中求解 ODE 的 CNF 向量场回归，通过条件概率路径构造可直接采样的速度监督，奠定具身流匹配动作专家的生成基础。"
---

# Flow Matching for Generative Modeling（ICLR 2023）

Yaron Lipman、Ricky T. Q. Chen、Heli Ben-Hamu、Maximilian Nickel、Matt Le（Meta AI FAIR / Weizmann Institute）。[原文 v2](https://arxiv.org/abs/2210.02747v2)，[ICLR 2023 论文](https://openreview.net/pdf?id=PqvMRDCJT9t)。本文讨论生成建模，并未进行机器人实验。

## 一句话定义

用可采样的条件概率路径及其已知速度训练神经网络向量场，推理从噪声通过 ODE 积分生成目标样本。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| FM | Flow Matching | 回归概率路径的向量场 |
| CFM | Conditional Flow Matching | 以样本条件路径构建等梯度目标 |
| CNF | Continuous Normalizing Flow | 连续可逆流 |
| OT | Optimal Transport | 论文的高斯条件位移插值 |
| NFE | Number of Function Evaluations | ODE 速度场求值次数 |

## 为什么重要

不必为每次训练更新模拟整个 CNF 轨迹；已知条件速度目标就能计算 MSE。图像生成的路径与求解器思想可迁移到机器人动作块，模型的条件输入、动作坐标和时序仍由后续机器人论文定义。

## 核心原理

设噪声起点 x0、数据 x1，时间 t∈[0,1]。向量场 vθ(x,t) 产生连续流，密度满足连续性方程。边缘概率路径及速度通常难以直接计算。Theorem 1 证明按条件密度加权的条件速度生成边缘路径；Theorem 2 在密度正、可交换积分且满足正则性假设时证明 FM 与 CFM 的梯度相同（两个目标相差与 θ 无关的常数）。

高斯条件路径 x(t)=μ(t)+σ(t)x0。Theorem 3 给出速度 μ'(t)+σ'(t)(x−μ)/σ；OT 例子取 μ=t·x1、σ=1−(1−σ_min)t，因此速度监督为 x1−(1−σ_min)x0。σ_min=0 的常见机器人线性插值是端点退化的极限特例；原论文用正的 σ_min 保证条件流可逆性。直线条件路径不证明混合后的边缘轨迹也笔直。

## 流程总览

```mermaid
flowchart TD
    A["训练：数据 x1 与噪声 x0"] --> B["随机时间 t 与指定条件路径"]
    B --> C["计算 x(t) 和解析目标速度 u(t)"]
    C --> D["网络预测速度 v"]
    D --> E["MSE 回归更新"]
    F["推理：初始噪声"] --> G["已训练向量场 + 数值 ODE"]
    E -.-> G
    G --> H["生成样本"]
```

## 评测对比与工程实践

原文 Table 1：ImageNet-32 FM-OT FID 5.02 / NFE 122，相同训练框架的 FM-Diffusion 6.37 / 193；ImageNet-64 FM-OT 14.45 / 138；ImageNet-128 FM-OT FID 20.9。NFE 随数值容差与求解器改变，不是部署毫秒数。Table 2 为图像超分，非机器人操作成功率。

原文附录 A/B 从连续性方程证明条件到边缘的关系，C 用反向 ODE 与 Hutchinson trace 估计 log-likelihood；D 推导扩散向量场，E 给出图像训练设定，F 比较样本与 NFE。后续作者团队的 [Flow Matching Guide and Code](https://arxiv.org/abs/2412.06264) 配套 [PyTorch 库](https://github.com/facebookresearch/flow_matching) 是 2024 年指南的实现，不应冒充这篇 2023 论文的原始训练代码。

在机器人中，把 x1 换成动作块 A、额外条件换成观测。不同实现可以令 t=1 为噪声并逆向积分；不要把 vθ 的生成时间速度误当做电机物理速度。SmolVLA 是这一设计的实际应用。

## 局限与风险

- 训练无 ODE 仿真不代表推理不需要数值积分；单步求解与泛化能力并非原文定理保证。
- 论文没有机器人观测、动作 schema、仿真或真机控制指标；图像质量不能换算成操作成功率。
- 未找到该 2023 论文独立的官方原始训练仓及对应权重；后续工具库独立许可（CC BY-NC 4.0）。

## 结论

CFM 的关键不是把噪声直接映射成动作，而是构造可监督的中间状态速度场，使概率路径学习不依赖训练时的逐步积分。

## 关联页面

- [流匹配与具身策略](../concepts/flow-matching-embodied-policy.md)
- [概率流形式化](../formalizations/probability-flow.md)
- [VLA](../methods/vla.md) / [Diffusion Policy](../methods/diffusion-policy.md)
- [SmolVLA](./paper-smolvla.md)
- [Adjoint Matching](./paper-adjoint-matching.md) · [VGG-Flow](./paper-vgg-flow.md) · [QAM](./paper-qam.md) — 面向流匹配的奖励对齐与强化学习后训练（全景见[最优控制视角](../queries/flow-policy-optimal-control-map.md)）

## 参考来源

- [全文归档](../../sources/papers/lipman_flow_matching_arxiv_2210_02747.md)
- [arXiv v2 PDF](https://arxiv.org/pdf/2210.02747v2)

## 推荐继续阅读

- [SmolVLA](./paper-smolvla.md)
- [具身流匹配](../concepts/flow-matching-embodied-policy.md)
