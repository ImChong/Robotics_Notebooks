---
type: entity
project_id: roboprobe
tags: [paper, robot-use-agent]
status: complete
updated: 2026-12-15
summary: "单独测通用模型通过非学习外壳控制机器人，避免把其贡献和预训练动作策略混在一起。"
arxiv: "2609.24170"
code: https://github.com/RoboProbe/RoboProbe
repository_owner: RoboProbe
original: ../../sources/papers/paper-roboprobe.md
sources:
  - ../../sources/papers/paper-roboprobe.md
related:
  - ../concepts/robot-use-agent.md
  - ../methods/robot-agent-harness.md
  - ../methods/agent-skill-packaging.md
---

# RoboProbe：RoboDojo 的 L3 通用模型控制评测 | An Unexpected Robot Policy: Early Evaluations of GPT-6 Astra on RoboDojo and Beyond

## 一句话定义

单独测通用模型通过非学习外壳控制机器人，避免把其贡献和预训练动作策略混在一起。

## 英文缩写速查

| 缩写 | 英文全称 | 本页语境 |
|---|---|---|
| RUA | Robot-Use Agent | 依据任务与反馈调度机器人的智能体 |

## 为什么重要

单独测通用模型通过非学习外壳控制机器人，避免把其贡献和预训练动作策略混在一起。

## 核心原理

三路图像和本体观测 → 模型给绝对末端目标或退出 → 非学习规划器执行 → 新观测。

```mermaid
flowchart LR
  N0["三路图像和本体观测"] --> N1
  N1["模型给绝对末端目标或退出"] --> N2
  N2["非学习规划器执行"] --> N3
  N3["新观测。"]
```

## 评测

同一官方仿真协议 2,100 回合，作者报告 28.97 分、22.48% 成功率。

## 与其他工作对比

比较时先对齐输入接口、模型是否更新、评测套件和统计量；不要把技术路线索引当统一榜单。

## 源码运行时序图

按 [RoboProbe README 的 L3 与 Lite runner 说明](https://github.com/RoboProbe/RoboProbe)区分入口。Lite 只用于快速检查，不是论文全量协议。

```mermaid
sequenceDiagram
  participant R as 评测 runner
  participant E as RoboDojo
  participant H as L3 外壳
  participant M as 模型
  R->>E: 加载固定任务与布局
  E-->>H: 图像和机器人观测
  H->>M: 请求动作目标
  M-->>H: 末端目标或退出
  H->>E: 交给规划与执行
  E-->>R: 阶段分与最终结果
```

## 工程实践

核查作者发布的版本和评测边界；如要复现，记录环境是否在推理时暂停、模型输入、动作接口和超时规则。

## 局限与风险

分数不等于成功率；硬件测试曾因不安全动作停止。独立于 RoboDojo 基准和 Galbot 评估。

## 结论

同一官方仿真协议 2,100 回合，作者报告 28.97 分、22.48% 成功率。 分数不等于成功率；硬件测试曾因不安全动作停止。独立于 RoboDojo 基准和 Galbot 评估。

## 关联页面

- [RUA 概念](../concepts/robot-use-agent.md)
- [机器人智能体外壳](../methods/robot-agent-harness.md)
- [智能体技能打包](../methods/agent-skill-packaging.md)

## 参考来源

- [作者原文或官方材料](https://arxiv.org/abs/2609.24170v1)
- [核对记录](../../sources/papers/paper-roboprobe.md)

## 推荐继续阅读

先看[一手材料](https://arxiv.org/abs/2609.24170v1)的任务与输入约定，再回到 [RUA 项目索引](../overview/robot-use-agent-december-2026-map.md)比较各路线。
