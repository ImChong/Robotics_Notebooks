---
type: entity
project_id: worldtruth
tags: [paper, robot-learning, tongji]
status: complete
updated: 2026-12-10
arxiv: "2612.11851"
code: https://github.com/worldtruth-benchmark/WorldTruth
project: https://worldtruth-benchmark.github.io/
original:
  - ../../sources/papers/worldtruth.md
sources:
  - ../../sources/papers/worldtruth.md
  - ../../sources/repos/worldtruth.md
  - ../../sources/sites/worldtruth.md
related:
  - ../methods/generative-world-models.md
  - ../methods/embodied-agent-benchmarking.md
summary: "检查世界模型是否在同一失败场景中生成貌似成功的结果，把画面质量、动作一致性与失败事件是否保留分开评分。"
---

# 评测机器人世界模型能否保留操作失败 / WorldTruth: Benchmarking Failure Fidelity in Robotic World Models

## 一句话定义

检查世界模型是否在同一失败场景中生成貌似成功的结果，把画面质量、动作一致性与失败事件是否保留分开评分。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| FEP | Failure-Event Preservation | 有效判定的视频对中保留目标失败的比例 |
| VAM | Visual Action Mismatch | 观察到的动作错配 |
| VSD | Visual Structural Defect | 观察到的视觉结构缺陷 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 同济大学、WorldMind 团队 |
| 作者或维护者 | WorldMind Team |

## 核心原理

利用程序模板在 RoboTwin 场景中构造异常，然后通过代理检查与人工确认打标签。基准覆盖 50 个任务、14 类失败和 506 个任务特定模板；117,128 是记录帧数，不是独立任务数。动作条件与文本条件使用不同的输入契约，应在各自赛道比较。

```mermaid
flowchart LR
  N0["把失败类别应用到桌面任务"] --> N1
  N1["程序生成与仿真回放"] --> N2
  N2["人工核验参考失败"] --> N3
  N3["按动作或文本分别条件生成"] --> N4
  N4["评估目标失败保留和其他视觉物理维度"]
```

## 源码运行时序图

**不适用。** 官方挑战数据有公开卡；代码仓在所核对版本只见许可，未核实可运行评估器。没有运行生成模型或裁判。

## 工程实践

官方挑战数据有公开卡；代码仓在所核对版本只见许可，未核实可运行评估器。没有运行生成模型或裁判。

## 评测

表 3 的动作条件轨中，Ctrl-World 加文本的 FEP 为 66.53%，只统计得到有效判定的样本。附录将 unknown 分别当作不匹配或匹配给出上下界。成功场景 RoboTwin-Clean50 并无目标失败，表 4 不报 FEP。

## 对比与消融

补充表 S4 中动作赛道人评共识与自动 FEP 判断的一致率为 75.54%；自动把 77 个标为 match，两位人工分别标 46 个，表明自动结果有高估倾向。视觉顺滑或者高 PSNR 不能代替目标失败保留；建议另外记录是否生成了约束上合理但任务目标错误的结果。

## 局限与风险

有效判定的分母和自动裁判置信度会影响 FEP。只有对照同一条参考失败与生成结果，才能把失败保真度和画质分离。

## 结论

把 **评估目标失败保留和其他视觉物理维度** 作为单独验证步骤。

- 对照原文或项目固定条件复现 **把失败类别应用到桌面任务**。
- 报告 **按动作或文本分别条件生成** 时保留本页给出的数据与环境边界。
- 区分论文或维护者报告与本次静态核对，不将后者写成运行复现。

## 关联页面

- [Generative World Models (生成式世界模型)](../methods/generative-world-models.md)
- [Embodied Agent Benchmarking · 具身智能体评测方法](../methods/embodied-agent-benchmarking.md)

## 参考来源

- [worldtruth · papers](../../sources/papers/worldtruth.md)
- [worldtruth · repos](../../sources/repos/worldtruth.md)
- [worldtruth · sites](../../sources/sites/worldtruth.md)

## 推荐继续阅读

- [WorldTruth: Benchmarking Failure Fidelity in Robotic World Models](https://arxiv.org/abs/2612.11851v1)
