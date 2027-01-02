---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2027-01-02
arxiv: "2410.12361"
venue: "ICLR 2025"
summary: "Paradigm shifting LLM agents from reactive response to proactive procedural assistance"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
sources:
  - ../../sources/papers/sun_awesome_ego_2410_12361_proactive-agent-shifting-llm-agents-from.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
original: ../../sources/papers/sun_awesome_ego_2410_12361_proactive-agent-shifting-llm-agents-from.md
authors:
  - "Yaxi Lu"
  - "Shenzhi Yang"
  - "Cheng Qian"
  - "Guirong Chen"
  - "Qinyu Luo"
  - "Yesai Wu"
  - "Huadong Wang"
  - "Xin Cong"
  - "Zhong Zhang"
  - "Yankai Lin"
  - "Weiwen Liu"
  - "Yasheng Wang"
  - "Zhiyuan Liu"
  - "Fangming Liu"
  - "Maosong Sun"
---

# Proactive Agent

**Proactive Agent: Shifting LLM Agents from Reactive Responses to Active Assistance** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 148/249** 篇，分组 **294 Real-time Streaming & Proactive Interaction**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2410.12361v3 作者元数据](https://arxiv.org/abs/2410.12361v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Paradigm shifting LLM agents from reactive response to proactive procedural assistance

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- Paradigm shifting LLM agents from reactive response to proactive procedural assistance
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph G["Environment Gym"]
        RD["真实世界数据：Activity Watcher 采集的事件"] --> SG["场景生成：由种子 job 生成 job、实体、实体状态与示例事件"]
        SG --> EG["事件生成：根据历史事件与环境状态生成新事件 E_t+1"]
        EG --> SM["状态维护：更新实体状态 S_t+1 与模拟时间"]
        SM --> EG
    end
    EG -->|"新事件 E_t"| PA["Proactive Agent：更新 memory，检测需求 Detect Needs，预测任务 P_t"]
    PA -->|"无潜在任务则保持沉默"| EG
    PA -->|"草稿预测 Draft Prediction"| UA["User Agent：判断接受或拒绝（由人工标注训练的 reward model 模拟）"]
    UA -->|"反馈 Feedback"| PA
    UA -->|"拒绝"| EG
    UA -->|"接受 Accepted Task"| EX["Task Execution：Proactive Agent 用工具在 Gym 中多轮执行"]
    EX --> EG
    UA -->|"用户活动 A_t"| EG
```

图依据：论文 §3.2 流程概述与 Fig.2、§3.3–§3.5、Fig.3。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 148/249 |
| 分组 | 294 Real-time Streaming & Proactive Interaction |
| 出处 | ICLR 2025 |
| 论文 | <https://arxiv.org/abs/2410.12361> |

## 核心机制（归纳）

### 策展导读要点

Paradigm shifting LLM agents from reactive response to proactive procedural assistance

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2410.12361) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **294 Real-time Streaming & Proactive Interaction** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Proactive Agent」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **294 Real-time Streaming & Proactive Interaction**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **主动触发精度与打扰率权衡**：依据 `arXiv:2410.12361`，Proactive Agent 在连续事件流（ProactiveBench 6,790 事件）中预测何时介入辅助；落地时须结合人类拒绝对话奖励微调触发阈值，防止高频误触发引起体验下降（清单条目未绑定公开源码）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2410.12361` 的论文实体节点，清单元数据未绑定可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2410_12361_proactive-agent-shifting-llm-agents-from.md`](../../sources/papers/sun_awesome_ego_2410_12361_proactive-agent-shifting-llm-agents-from.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2410.12361>
- [arXiv PDF](https://arxiv.org/pdf/2410.12361)：已通读方法部分（实验与附录以略读为准）：§3.1 任务定义、§3.2 流程概述、§3.3 Environment Gym、§3.4 Proactive Agent、§3.5 User Agent

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2410.12361)
