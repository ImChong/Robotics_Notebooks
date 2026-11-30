---
type: entity
project_id: visual-world-models-see-force
arxiv: "2611.34422"
tags: [paper, robotics, tum]
status: complete
updated: 2026-11-30
summary: "用冻结视觉表征与轻量探针，分开测试有没有接触、力随时间怎么变以及力到底多大。"
original:
  - ../../sources/papers/visual-world-models-see-force_arxiv_2611_34422.md
sources:
  - ../../sources/papers/visual-world-models-see-force_arxiv_2611_34422.md
related:
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
  - ./paper-deform360-deformable-visuotactile-dataset.md
  - ../../roadmap/depth-contact-manipulation.md
---

# 视觉世界模型看得出力吗 / Can Visual World Models See Force?

## 一句话定义

用冻结视觉表征与轻量探针，分开测试有没有接触、力随时间怎么变以及力到底多大。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action Model | 视觉语言动作模型 |
| JEPA | Joint-Embedding Predictive Architecture | 联合嵌入预测 |
| LoRA | Low-Rank Adaptation | 低秩适配 |

## 核心信息

- **作者／机构：** Felix Tristram 等；慕尼黑工业大学与 MCML
- **提交／版本：** 11 月 25 日；[arXiv:2611.34422v1](https://arxiv.org/abs/2611.34422v1)
- **公开实现：** 未核实论文配套可运行代码。

## 为什么重要

能识别接触时刻不表示观测可以取代力传感器，也不能将任务成功等同于测得了力值。

## 核心原理

1. 在 Hoi! 与 RH20T 对齐视频和力，比较图像、视频、世界模型及策略的冻结表示。
2. 用简单读出比较接触识别、时间跟踪和量值读出，再做严格接触帧与不同人机视角的对照。
3. 对 V-JEPA 2.1 做力监督和 LoRA 对照，区分通用视觉先验、明确力标签与机器人后训练。

## 流程总览

```mermaid
flowchart LR
  A["同步视频与力信号"] --> B
  B["固定预训练表示"] --> C
  C["监督训练轻量探针"] --> D
  D["分开评估接触与力"] --> E
  E["比较视角和后训练"]
```

## 源码运行时序图

不适用。未核实论文配套可运行代码。

## 实验与评测

每两帧取力向量模长的均值，不预测方向或扳手。以 2 N 阈值的 AUROC 测接触，逐轨迹相关性测节奏，接触帧 R² 测力幅度；冻结表示解释力幅度的方差不超过约 17%。表 4 在 RH20T 加入力监督后，V-JEPA 2.1 的相关性 0.185→0.325，接触 R² 0.098→0.234；跨到 Hoi! 不重训时相关性有提升，但 R² 仍为负，幅度不迁移。

## 结论

用冻结视觉表征与轻量探针，分开测试有没有接触、力随时间怎么变以及力到底多大。

- 使用同步时钟并控制镜头、物体和接触阶段。
- Deform360 收集用于形变交互的视觉触觉数据；本工作追问冻结表示中已经存在哪种力信息。
- 探针分数受可见性和读出容量影响，64 帧约 8.5 秒的离线窗口不是实时因果估计。接触时序变好不代表换传感器后力值仍准确。

## 与其他工作对比

- [Deform360](paper-deform360-deformable-visuotactile-dataset.md)：Deform360 收集用于形变交互的视觉触觉数据；本工作追问冻结表示中已经存在哪种力信息。

## 工程实践

使用同步时钟并控制镜头、物体和接触阶段；报告严格接触条件下的误差与每条轨迹的相关性。

## 局限与风险

探针分数受可见性和读出容量影响，64 帧约 8.5 秒的离线窗口不是实时因果估计。接触时序变好不代表换传感器后力值仍准确。

## 关联页面

- [方法背景](../methods/generative-world-models.md)
- [相关任务](../tasks/manipulation.md)
- [学习路线 Stage 1](../../roadmap/depth-contact-manipulation.md)

## 参考来源

- [原文核验与版本归档](../../sources/papers/visual-world-models-see-force_arxiv_2611_34422.md)


## 推荐继续阅读

- [原文入口](https://arxiv.org/abs/2611.34422v1) · [PDF](https://arxiv.org/pdf/2611.34422v1) · [HTML](https://arxiv.org/html/2611.34422v1)
