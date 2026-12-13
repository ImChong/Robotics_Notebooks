---
type: entity
project_id: reveal-inhand
arxiv: "2612.16866"
project: https://reveal-inhand.github.io/
status: complete
updated: 2026-12-13
tags: [paper, dexterous-manipulation, humanoid]
original:
  - ../../sources/papers/reveal_inhand_arxiv_2612_16866.md
sources:
  - ../../sources/papers/reveal_inhand_arxiv_2612_16866.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../tasks/manipulation.md
summary: "灵巧手边稳定持物，边主动翻转物体，露出被遮挡的目标标记。"
---

# REVEAL：灵巧手在手操作中的主动视觉探索 | REVEAL: Agentic In-Hand Manipulation for Visual Exploration

Jiaju Yin、Ke Zhang、Zhenhui Zhang 等（港科大广州、BrainCo、CMU）。arXiv v1，2026 年 12 月 10 日提交、12 月 11 日列入 cs.RO。

## 一句话定义

灵巧手边稳定持物，边主动翻转物体，露出被遮挡的目标标记。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| RGB-D | Color and Depth | 用于估计物体姿态的彩色与深度观测 |

## 为什么重要

如果初始视角看不到标记，多次用同一张图片推理不能替代获得新观测。

## 核心机制

高层智能体决定旋转方向、时长和最终展示姿态；低层用抗遮挡位姿估计及本地控制持续跟踪，等待高层决策时仍托住物体。

```mermaid
flowchart LR
    A["目标描述与当前图像"] --> B
    B["选择转动方向与时长"] --> C
    C["低层保持物体稳定并执行"] --> D
    D["新视角识别标记"]
```

## 实验与评测

6 种仿真物体平均成功率 70.4%，最强对照 44.2%；真机 Revo3 与 RealSense D405 上，4 种物体各测 20 次，70/80 对最强对照 53/80，成功要求无掉落且姿态误差在 15° 内。

## 与对照方法比较

固定初始帧的对照即使允许反复调用模型也难补回收益；结果验证的是主动取视角及展示能力，而非通用灵巧操作。

## 工程实践与局限

低层策略按物体训练，不代表对从未见过的对象泛化；遮挡过多或标记不清会影响估计。项目演示不代表公开训练代码。

## 结论

对标记不可见的问题，先改善可观察性，再提高推理预算。实机结果依赖能稳定持物的低层与按对象训练的控制器。

## 关联页面

- [Agentic Manipulation Policies：可编程的智能体机器人操作策略](../methods/agentic-manipulation-policies.md)
- [Manipulation](../tasks/manipulation.md)

## 参考来源

- [原文核对归档](../../sources/papers/reveal_inhand_arxiv_2612_16866.md) · [arXiv v1](https://arxiv.org/abs/2612.16866v1) · [PDF](https://arxiv.org/pdf/2612.16866v1) · [HTML](https://arxiv.org/html/2612.16866v1) · [作者资料](https://reveal-inhand.github.io/)

## 推荐继续阅读

先对照仿真与真机结果、初始帧对照，再检验本地输入、控制接口及测量口径是否与原文一致。
