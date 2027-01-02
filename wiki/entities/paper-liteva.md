---
type: entity
project_id: liteva
tags: [paper, robot-learning, pku, nyu]
status: complete
updated: 2027-01-02
arxiv: "2612.07734"
code: https://github.com/aitu-tech/LiteVA
original:
  - ../../sources/papers/liteva.md
sources:
  - ../../sources/papers/liteva.md
  - ../../sources/repos/liteva.md
related:
  - ../methods/action-chunking.md
  - ../methods/vla.md
summary: "§4 的 ConvNeXt V2 Atto 负责编码视觉，策略将任务 ID、状态和视觉合成条件；从本体条件的可学习源分布开始生成动作块。"
authors:
  - "Bo Zhan"
  - "Junhao Tan"
  - "Rouru Ruan"
  - "Heshuai Li"
  - "Dongxu Zhou"
  - "Liang Zhang"
  - "Zhijun Yang"
  - "Wenhai Hu"
  - "Weihao Yu"
---

# 用于实时工业操作的紧凑任务条件视觉动作策略 / LiteVA: A Compact Task-Conditioned Vision-Action Policy for Real-Time Industrial Manipulation

> 署名核对（2027-01-02）：[arXiv:2612.07734v1 作者元数据](https://arxiv.org/abs/2612.07734v1)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

§4 的 ConvNeXt V2 Atto 负责编码视觉，策略将任务 ID、状态和视觉合成条件；从本体条件的可学习源分布开始生成动作块。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MoT | Mixture of Transformers | 融合上下文和动作专家 |
| VLA | Vision-Language-Action | 视觉语言动作策略或实验对照 |
| SR | Success Rate | 任务达成比例，区别于过程或归一化分数 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 杰克科技、Aitu 具身智能、北京大学、纽约大学 |
| 论文 | arXiv:2612.07734v1 |

## 核心原理

§4 的 ConvNeXt V2 Atto 负责编码视觉，策略将任务 ID、状态和视觉合成条件；从本体条件的可学习源分布开始生成动作块。任务 ID 由工位调度给定，模型不负责开放语言落地。

```mermaid
flowchart LR
  N0["上游调度提供任务 ID"] --> N1
  N1["多视角 RGB 与本体观测编码"] --> N2
  N2["PrefixMoT 融合视觉状态和任务"] --> N3
  N3["本体条件源先验与流匹配"] --> N4
  N4["动作块与重新规划"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant S0 as scripts/serve_policy.py 载入检查点与适配器
  participant S1 as VAPolicyAdapter 请求 PolicyRuntime
  participant S2 as PolicyRuntime.predict 规范化并调 VisionActionPolicy
  participant S3 as 返回动作块
  S0->>S1: 持有运行时并转交请求
  S1->>S2: 规范化后预测
  S2->>S3: 输出动作块
```

入口：[scripts/serve_policy.py](https://github.com/aitu-tech/LiteVA/blob/6b9b8039a870903c9a6dd9df4fe291260bca0904/scripts/serve_policy.py)。

## 工程实践

作者已公开可追溯入口。本次仅静态核对源码，未训练、跑仿真或部署真机。

## 评测

§5–6：固定 500 案例的 RoboTwin 2.0 上作者报 78.5%，同设定 SmolVLA 30.3%；Franka FR3 四项任务总计 67/100 对 50/100。954 万参数模型在 Jetson AGX Orin 上 14.2 ms 对应 TensorRT 的仿真任务检查点和 50 步动作块，不是实机端到端完成时间。

## 对比与消融

若上游能稳定提供工位任务 ID，可以和语言模型做同条件成本对照；需要理解任意新指令的工位并非这组实验覆盖的目标。对比嵌入式系统时应分别测推理和执行。

## 局限与风险

结果只覆盖原文的机器、任务与评测条件；本次收录不构成独立复验。

## 结论

复现时先对齐 **上游调度提供任务 ID** 的输入条件，再对照原文结果。

- 单独记录 **本体条件源先验与流匹配** 的效果，不以模块指标替代端到端结果。
- 保留论文基线、样本数与试验设置，分开报告成功率和其他分数。
- 公开内容以本页所列版本为准，不用演示或发布承诺替代实现。

## 关联页面

- [Action Chunking（动作块输出）](../methods/action-chunking.md)
- [VLA（Vision-Language-Action）](../methods/vla.md)

## 参考来源

- [liteva · papers](../../sources/papers/liteva.md)
- [liteva · repos](../../sources/repos/liteva.md)

## 推荐继续阅读

- [LiteVA: A Compact Task-Conditioned Vision-Action Policy for Real-Time Industrial Manipulation](https://arxiv.org/abs/2612.07734v1)
