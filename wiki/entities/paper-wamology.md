---
type: entity
project_id: paper-wamology
arxiv: "2612.29375"
project: https://research.nvidia.com/labs/srl/projects/wamology/
status: complete
updated: 2026-12-20
tags: [robotics, generative-world-models, imitation-learning]
summary: "在统一训练与评测协议下拆分视频预训练、视频监督、未来条件、动作耦合与感知表征的作用。"
original: ../../sources/papers/paper-wamology.md
sources:
  - ../../sources/papers/paper-wamology.md
related:
  - ../methods/generative-world-models.md
  - ../methods/imitation-learning.md
---

# WAMology：世界动作模型的受控设计对照 / WAMology: What Matters in World Action Modeling

## 一句话定义

在统一训练与评测协议下拆分视频预训练、视频监督、未来条件、动作耦合与感知表征的作用。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| WAM | World Action Model | 融合未来预测和动作建模 |
| VAE | Variational Autoencoder | 将视频压缩为用于预测的潜状态 |
| OOD | Out of Distribution | 指超出训练分布的评测条件 |

## 为什么重要

一个几乎满分的基准给改进留下的空间很小。把同一项消融拿到更难的分布外任务再测，才能发现组件是不是只在困难条件下有用。

## 方法与核心原理

同一框架替换单项设计，在不同训练数据和评测分布上报告结果；将饱和的近分布基准与跨本体、分布外及真机试验并列。

```mermaid
flowchart TD
  N0["固定训练与评测协议"] --> N1
  N1["逐项改变世界动作模型组件"] --> N2
  N2["分别评测近分布及跨分布"] --> N3
  N3["组合有效配置并复验"]
```

## 评测与对比

作者报告超过 200 个策略、300 万次评测滚动。DROID 训练在 RoboLab-120 零样本评测中，完整模型 38.4%，同时去掉未来条件和视频损失为 2.6%；标准 LIBERO 上的差异小得多。

### 原文补充核对

图 4 / 附录 D.1：RoboLab-120 的完整设定 38.4%，保留视频损失但只给动作头上下文 13.9%，在相同上下文接口下再去掉视频损失 2.6%，不可把总差都归给视频损失。语义和视角不是同一种扰动：仅上下文在 LIBERO Plus/PRO/MAX 新相机子集反而高 6.6/18.7/3.8 个百分点。表 4 真机历史版本 80.0% 对 60.6%，但每块执行 15 对 24 步；附录表 17 的同为 15 步仿真对照才固定了动作长度。

## 结论

**未来预测和视频监督的贡献随数据与测试分布而变，应在受控条件下逐项衡量。**

1. 先只改动作头能读取的信息，再固定这个接口比较保留和去掉视频损失。RoboLab-120 的 38.4%、13.9% 和 2.6% 对应这三个设定。
2. 分别报告饱和的近分布基准、变化指令和新相机视角。同一种未来条件在不同扰动下可能产生不同收益。
3. 比较真机模型版本前，对齐每个动作块执行的步数。表 4 的两项结果分别来自每块执行 15 步和 24 步的设置，附录表 17 提供同为 15 步的仿真对照。

## 工程实践

先固定评测任务与对照配置，分别保存策略和执行环境版本，再按论文的统计口径对照数据。

## 源码运行时序图

**不适用**。论文说明将发布代码和模型。截至 2026-12-20，官方项目页尚未列出可运行入口。[WAMology 项目页](https://research.nvidia.com/labs/srl/projects/wamology/)

## 局限

不能从单个基准推断视频分支普遍无用或普遍必要；表中结果的前提包括数据、表征、观察视角和相同的训练协议。

## 关联页面

- [Generative World Models](../methods/generative-world-models.md)
- [Imitation Learning](../methods/imitation-learning.md)

## 参考来源

- [原文核对记录](../../sources/papers/paper-wamology.md)

## 推荐继续阅读

- 对照图 4 和附录 D.1 的条件消融，以及附录表 17 的动作块长度对照。[作者原文 v1](https://arxiv.org/abs/2612.29375v1)
