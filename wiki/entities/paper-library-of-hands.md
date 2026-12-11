---
type: entity
project_id: library-of-hands
tags: [paper, world-model, model-predictive-control, test-time-adaptation, system-identification]
status: complete
updated: 2026-12-10
arxiv: "2611.12678"
venue: "arXiv preprint"
summary: "冻结世界模型，在部署时由观测反演作用动作、辨识命令映射，并保存曾见映射用于闭环规划。"
original: ../../sources/papers/library_of_hands_arxiv_2611_12678v1.md
sources:
  - ../../sources/papers/library_of_hands_arxiv_2611_12678v1.md
related:
  - ../methods/generative-world-models.md
  - ../methods/model-predictive-control.md
  - ./paper-lewm.md
  - ./paper-vjepa2.md
  - ./robocasa.md
title: "Library of Hands: Fix the Hands, Not the World Model | 动作映射库：校准动作接口，不改世界模型"
---

# Library of Hands: Fix the Hands, Not the World Model | 动作映射库：校准动作接口，不改世界模型

## 一句话定义

LoH 保留世界模型权重不变，用它反演观测中的有效动作，再在线辨识、保存并复用从规划器命令到机器人实际动作的映射。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| LoH | Library of Hands | 可积累和复用的命令映射库 |
| LeWM | LeWorldModel | 主实验使用的潜空间动力学模型 |
| CEM | Cross-Entropy Method | 在候选命令序列上反复采样和筛选 |
| MPC | Model Predictive Control | 用模型预测以及在线反馈重规划 |

## 为什么重要

换动作坐标、增益或延迟后，预测器可能仍能描述场景变化，但规划器的命令不再产生预期动作。LoH 把这类接口漂移和动力学本身变了分开处理。题目中的 hand 是映射，不是机械手、手部识别或抓取数据。

## 核心机制

1. **反演。** 以相隔五个控制步的编码观测为输入，固定预测器，优化能解释潜状态变化的动作。按块合计有效动作；局部雅可比给辨识可信度，挡住或接近饱和时不能硬信读数。标称条件下预校准尺度及残差门限，因此不重新训练网络不等于不需要数据。
2. **辨识。** 将已发命令与反演的净动作比较，在单位、转动缩放、镜像、一般线性和仿射五类映射及 0–5 步延迟上估计证据，另处理已知执行器裁剪。辨识取决于命令激励及信息矩阵的秩，不仅是积累了多少块。
3. **记忆。** 已存映射和新映射解释竞争；优先延续上一配置，有足够新证据才写入新条目。排除最小奇异值低于 0.2 的近退化估计，以免把阻挡当成新的映射。
4. **再规划。** CEM 用候选命令经过所选映射、延迟、限幅后的动作来做模型滚动预测；预测误差越阈时提前重规划。

```mermaid
flowchart LR
    A["发送命令并取得块前后观测"] --> B["用冻结世界模型反演净动作"]
    B --> C["按可辨识度加权比较动作映射"]
    C --> D["复用已存映射或保留新候选"]
    D --> E["CEM 以映射后的动作滚动预测"]
    E --> A
```

## 工程实践

先用可控仿真辨别是命令接口变化、相机超出预测器有效视角，还是物体物理条件变了。分别记录命令与应用动作、块间残差、激励方向、估计延迟、切换首块失败和标称条件误触发率。不要让还没验证的映射接管真机安全限位，也不要把带图的算法描述当成可运行源码。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 评测与对比

| 实验范围 | 冻结规划器 → LoH | 读数边界 |
|---|---|---|
| LeWM，PushT／Reacher／Two-Room，20 个新种子，有变化的 S1–S3 | 28.6% → 62.3% | 所有回合，仿真 |
| 同一锁定测试，已见映射返回时 | 26.6% → 60.4% | 返回后的前两个回合子集 |
| 同一测试，无变化 S4 | 78.1% → 77.5% | 降 0.6 个百分点，并非没有代价 |
| RoboCasa place，真实 DROID 数据预训练的三种模型 | DINO-WM 7.8% → 26.6%；V-JEPA 2-AC 21.9% → 35.9%；JEPA-WM 14.1% → 21.9% | S1 返回子集，8 种子；只有前两者满足论文在返回、标称表现及读数上设的全部门槛 |

锁定测试的 true-hand 对照只有 12 个种子；应以这 12 个种子的 28.4%／62.4%／77.5%（冻结／LoH／真值映射）比较，不能混用总体分数。与大模型推理提速不同，论文的 LoH 单次规划反而更贵，每环境步较便宜主要来自重规划次数更少。

## 结论

冻结动力学预测器并学习小型动作映射，适用于可以观察到且会重复出现的接口变化；它不是任意动力学变化的通用适配，更不是跨机器人或真机安全的验证。

## 局限与风险

回合首块会沿用上次的映射，回合内切换才发现时也可能太晚；状态相关的非线性动作接口不在固定映射族内。PushT 只变摩擦或质心的对照中，LoH 比冻结规划器低 5.0 个百分点。相机变化测试仍要求预测器对新视图有效；DINO-WM、JEPA-WM 的一些设置使用本体状态，不能把所有读数概括成纯视觉。未见 LoH 官方实现及完整实验工件，本文也无真机闭环结果。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md) · [模型预测控制](../methods/model-predictive-control.md)
- [LeWM](./paper-lewm.md) · [V-JEPA 2](./paper-vjepa2.md) · [RoboCasa](./robocasa.md)

## 参考来源

- [arXiv v1 全文归档](../../sources/papers/library_of_hands_arxiv_2611_12678v1.md) · [作者 PDF](https://arxiv.org/pdf/2611.12678v1)

## 推荐继续阅读

- [LeWM：潜空间动力学与闭环规划](./paper-lewm.md)
- [论文附录 B：映射与延迟的可辨识条件](https://arxiv.org/html/2611.12678v1)
