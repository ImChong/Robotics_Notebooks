---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, paper]
status: complete
updated: 2026-12-12
arxiv: "2312.07843"
summary: "把基础模型用于机器人策略、空间感知和高层决策的不同连接方式整理成可比较的技术版图。"
related:
  - ../methods/robot-policy-learning.md
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
original:
  - ../../sources/papers/pai-audit-2312-07843.md
sources:
  - ../../sources/papers/pai-audit-2312-07843.md
  - ../../sources/papers/pai_awesome_2312_07843_foundation-models-in-robotics.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
---

# 机器人基础模型：应用、挑战与未来 | Foundation Models in Robotics: Applications, Challenges, and the Future

## 一句话定义

把基础模型用于机器人策略、空间感知和高层决策的不同连接方式整理成可比较的技术版图。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| FM | Foundation Model | 可适配多任务的预训练模型 |
| VLM | Vision-Language Model | 图文模型 |
| LLM | Large Language Model | 语言模型 |

## 为什么重要

开放词表识别、文本规划和语言条件低层模仿分别解决不同问题；一项感知结果不是机器人端到端完成任务的证据。

## 核心机制（归纳）

§II 区分预训练/下游适配与不同模态模型；§III 梳理语言条件模仿、规划与控制；§IV 展开开放词表检测、分割、三维语义、可供性及预测，§V 讨论通才和模拟器。

## 流程总览

```mermaid
flowchart LR
  A["识别预训练模态"]
  B["选择感知规划或控制接口"]
  C["核对各自原始测评"]
  D["检查数据和安全边界"]
  A --> B --> C --> D
```

## 核心信息

| 字段 | 内容 |
|---|---|
| 作者 | Roya Firoozi、Johnathan Tucker、Stephen Tian 等 |
| arXiv | 2312.07843 |
| 原文 | [核对版本](https://arxiv.org/pdf/2312.07843v1) |
| 策展入口 | [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) |

## 评测与指标

原文是综述，按应用列代表工作和公开证据，没有同一数据预算下重跑所有方法。适合查论点与代表论文，不宜复用二手转引给模型排名。

## 与其他工作对比

开放词表识别、文本规划和语言条件低层模仿分别解决不同问题；一项感知结果不是机器人端到端完成任务的证据。

## 工程实践

选型时先记录基础模型接感知、规划还是动作输出；将数据许可、动作接口、闭环动作节拍及错误恢复作为独立列，再回到每项原始实验核对。

## 结论

把基础模型用于机器人策略、空间感知和高层决策的不同连接方式整理成可比较的技术版图。

- 复现时落实输入与协议：选型时先记录基础模型接感知、规划还是动作输出；将数据许可、动作接口、闭环动作节拍及错误恢复作为独立列，再回到每项原始实验核对。
- 对外引用分清证据口径：原文是综述，按应用列代表工作和公开证据，没有同一数据预算下重跑所有方法。适合查论点与代表论文，不宜复用二手转引给模型排名。
- 不外推超出原文的结论：数据稀缺、物理落地、语义幻觉、不确定性和安全没有被同一技术消除；该版为 2023 年快照，不能代表后续全部模型。

## 局限与风险

数据稀缺、物理落地、语义幻觉、不确定性和安全没有被同一技术消除；该版为 2023 年快照，不能代表后续全部模型。

## 关联页面

- [方法入口](../methods/vla.md)
- [任务或方法入口](../methods/robot-policy-learning.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)

## 参考来源

- [原文核对归档](../../sources/papers/pai-audit-2312-07843.md)
- [原策展索引归档](../../sources/papers/pai_awesome_2312_07843_foundation-models-in-robotics.md)，仅保留索引来源。

## 推荐继续阅读

- [核对版本全文](https://arxiv.org/pdf/2312.07843v1)
