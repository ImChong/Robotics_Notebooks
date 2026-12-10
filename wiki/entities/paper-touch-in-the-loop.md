---
type: entity
project_id: touch-in-the-loop
tags: [paper, robot-learning, buaa, nus, fudan]
status: complete
updated: 2026-12-10
arxiv: "2612.13532"
project: https://bl9cksheep.github.io/touch-in-the-loop/
code: https://github.com/bl9cksheep/touch-in-the-loop-code
original:
  - ../../sources/papers/touch-in-the-loop.md
sources:
  - ../../sources/papers/touch-in-the-loop.md
  - ../../sources/repos/touch-in-the-loop.md
  - ../../sources/sites/touch-in-the-loop.md
related:
  - ../methods/tactile-impedance-control.md
  - ../methods/robot-sensor-integration.md
summary: "§3–4 与附录 A–B：TouchAtlas 有 32,081 条轨迹、105 项任务、26 种接触行为。"
---

# 面向富接触操作的分层视触觉世界动作模型 / Touch in the Loop: Hierarchical Visuo-Tactile World Action Models for Contact-Rich Manipulation

## 一句话定义

§3–4 与附录 A–B：TouchAtlas 有 32,081 条轨迹、105 项任务、26 种接触行为。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SIM | Streaming Interaction Modulation | 用实时触觉更新下一段计划 |
| VLA | Vision-Language-Action | 视觉语言动作策略或实验对照 |
| SR | Success Rate | 任务达成比例，区别于过程或归一化分数 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 北京航空航天大学、新加坡国立大学、它石智航、复旦大学、中国科学院自动化研究所 |
| 论文 | arXiv:2612.13532v1 |

## 核心原理

§3–4 与附录 A–B：TouchAtlas 有 32,081 条轨迹、105 项任务、26 种接触行为。TouchCompass 区分活触觉对当前动作的修正、交互状态对下一块预测的修正。验证时应同步记录触觉采样、动作下发与更新预测的时间戳。

```mermaid
flowchart LR
  N0["同步 RGB 触觉和状态"] --> N1
  N1["慢通路联合预测视频触觉和动作"] --> N2
  N2["快通路执行时修正接触"] --> N3
  N3["中频聚合交互状态"] --> N4
  N4["调制下一动作块去噪"]
```

## 源码运行时序图

**不适用。** 官方代码仓仅 README；数据集需申请后走 ModelScope；模型卡人工审批，快照无权重。

## 工程实践

官方代码仓仅 README；数据集需申请后走 ModelScope；模型卡人工审批，快照无权重。

## 评测

表 2 八项真机任务等权平均归一化任务分 73.75，经 TouchAtlas 预训练为 79.75，不是两种成功率。项目仓是发布说明；数据完整版走 HF 申请审批后提供 ModelScope 入口，勿假定全部从 HF 可直接下载。检查模型卡与实际权重文件后再宣称可跑。

## 对比与消融

固定慢模型、动作与触觉输入，分别关掉当前动作修正与下一块调制，才有助于拆出两个环节的贡献。

## 局限与风险

结果只覆盖原文的机器、任务与评测条件；本次收录不构成独立复验。

## 结论

复现时先对齐 **同步 RGB 触觉和状态** 的输入条件，再对照原文结果。

- 单独记录 **中频聚合交互状态** 的效果，不以模块指标替代端到端结果。
- 保留论文基线、样本数与试验设置，分开报告成功率和其他分数。
- 公开内容以本页所列版本为准，不用演示或发布承诺替代实现。

## 关联页面

- [Tactile Impedance Control（基于触觉反馈的阻抗控制）](../methods/tactile-impedance-control.md)
- [Robot Sensor Interface and Integration · 机器人传感器接口与集成](../methods/robot-sensor-integration.md)

## 参考来源

- [touch-in-the-loop · papers](../../sources/papers/touch-in-the-loop.md)
- [touch-in-the-loop · repos](../../sources/repos/touch-in-the-loop.md)
- [touch-in-the-loop · sites](../../sources/sites/touch-in-the-loop.md)

## 推荐继续阅读

- [Touch in the Loop: Hierarchical Visuo-Tactile World Action Models for Contact-Rich Manipulation](https://arxiv.org/abs/2612.13532v1)
