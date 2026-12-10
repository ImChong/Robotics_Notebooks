---
type: entity
project_id: pat-local-physical-agent
tags: [paper, vla, agentic-robotics, manipulation, imitation-learning]
status: complete
updated: 2026-12-10
arxiv: "2612.04896"
project: "https://lukelin-web.github.io/pat-website/"
summary: "PAT 保持高层编排器不变，采集自身成功且无工具代做的回合，用实际部署时的子目标微调执行层 π₀.₅；将编排器蒸馏到本地 VLM，部署无需云 API。"
original: ../../sources/papers/pat-local-physical-agent.md
sources:
  - ../../sources/papers/pat-local-physical-agent.md
related:
  - ../methods/agent-planning-feedback.md
  - ../methods/behavior-cloning.md
  - ../tasks/manipulation.md
  - ./paper-pi05-open-world-vla.md
title: "PAT: A Local Physical Agent That Teaches Its Own VLA｜在本地编排闭环中自举动作策略"
---

# PAT: A Local Physical Agent That Teaches Its Own VLA｜在本地编排闭环中自举动作策略

## 一句话定义

PAT 不只给通用 VLA 加一层拆任务的编排器，还让 VLA 在这个特定编排器实际产生的子目标与状态分布下学习。

## 英文缩写速查

| 缩写 | 英文 | 本文含义 |
|---|---|---|
| VLM | Vision-Language Model | 高层分解、监控与决策 |
| VLA | Vision-Language-Action Model | 将观测及子目标变成关节动作 |
| SFT | Supervised Fine-Tuning | 对筛选的过程数据作监督微调 |
| API | Application Programming Interface | 最终运行不要求云端模型 API |

## 为什么重要

直接用完整任务原句或来自另一执行器的示范微调底层，有可能得到会完成单步却和上层编排不合拍的策略。PAT 把 [规划反馈](../methods/agent-planning-feedback.md)、[行为克隆](../methods/behavior-cloning.md)和实际部署的接口绑在同一采集环里。

## 核心机制

- GPT-5.5 在 33 项 Robolab-Vague 任务上产生成功编排轨迹，含对象被人为移走或掉落的情况，蒸馏到 Qwen3.8-27B。编排器读视觉与目标，逐次派发一个子目标，决定是否重试或用抓放工具补救。
- 采集时冻结 π₀.₅-DROID。为每一步保存观测、编排器实际发的子目标、动作及动作来源；丢弃失败回合和任何工具介入回合，并去掉暂停步。这样不会把“策略抓错后被工具救回”的动作当成示范。
- 用保留轨迹与原 DROID 帧各半做一轮监督微调；部署只换 VLA 权重，原编排器、提示词和工具接口保持不变。另测用零样本本地 VLM 依据首末图判成败的分支，不需要训练奖励模型。

```mermaid
flowchart LR
  T["教师成功决策轨迹"] --> O["蒸馏本地 VLM 编排器"]
  O --> S["发子目标与监控"]
  S --> A["π₀.₅ 执行与记录动作来源"]
  A --> F["仅保留成功且无工具回合"]
  F --> R["混合 DROID 做监督微调"]
  R --> U["部署时只替换执行器"]
  O --> U
```

## 工程实践

复用 [π₀.₅](./paper-pi05-open-world-vla.md) 思路时，先把「编排器不变、只改执行器」做成对照，同时记录执行器、工具、等待三类动作来源。在[机械臂操作](../tasks/manipulation.md)中至少分别报告全系统成功、纯 VLA 完成和阶段进度，避免恢复行为遮住底层误差。未找到 PAT 自身的公开代码，图为论文流程，不是源码时序。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 实验与对比

- 表 1 同协议下 RoboVoLo：π₀.₅ 单独 12.4%、冻结 VLA 的 PAT 31.0%、完整 PAT 33.9%。最大 +21.5 个百分点是整体相对独立模型；同编排器下该项自举收益为 +2.9 个百分点。
- 同编排器的 RoboLab-Gen-243/729 分别提高 13.1/8.0 个百分点；使用首末帧的本地 VLM 代替仿真成功信号时，243 个生成任务上提高 7.8 个百分点。
- UR3 三项任务汇总 55.0% 对冻结版 33.3%；编排器由仿真蒸馏，执行器仍在该真机的自采成功数据上微调，不是纯仿真零样本迁移。

## 结论与局限

把编排器给出的实际子目标写进训练数据，是本研究比单纯扩数据更可迁移的一点。一轮自举仍需基础策略先能完成部分采集任务；新场景失败过多或成功判断失真时，训练信号会变弱。任务专用的 VLA、云教师前期蒸馏和本地部署应分开理解。无公开实现可独立复跑，未执行训练或真机实验。

## 关联页面

- [规划反馈](../methods/agent-planning-feedback.md) · [行为克隆](../methods/behavior-cloning.md) · [机械臂操作](../tasks/manipulation.md)

## 参考来源

- [PAT 作者原文、附录与项目页核对](../../sources/papers/pat-local-physical-agent.md)

## 继续阅读

- [PAT 项目页](https://lukelin-web.github.io/pat-website/) · [论文 v1](https://arxiv.org/abs/2612.04896v1)
