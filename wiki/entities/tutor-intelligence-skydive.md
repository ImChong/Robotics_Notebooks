---
type: entity
project_id: tutor-intelligence-skydive
project: https://tutorintelligence.com/
status: complete
updated: 2026-12-26
tags: [tutor-intelligence, agentic-robotics, manipulation]
summary: "Tutor Intelligence 的联合创始人报告，用临时网页控制界面让 Skydive 根据口头指令在机器人上首次完成简单操作。"
original: ../../sources/blogs/tutor-intelligence-skydive-2026-12-26.md
sources:
  - ../../sources/blogs/tutor-intelligence-skydive-2026-12-26.md
related:
  - ./openai-skydive.md
  - ../methods/robot-agent-harness.md
  - ../tasks/manipulation.md
---

# Tutor Intelligence：Skydive 机械臂拾放演示

## 一句话定义

Tutor Intelligence 的联合创始人报告，用临时网页控制界面让 Skydive 根据口头指令在机器人上首次完成简单操作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| GUI | Graphical User Interface | 网页操作面板 |
| CUA | Computer Use Agent | 桌面动作模型 |
| EEF | End Effector | 末端执行器 |

## 核心信息

| 字段 | 内容 |
|---|---|
| 机构 | 工业机器人公司（Tutor Intelligence） |

## 为什么重要

验证的是熟悉的 GUI 是否足以让未经专项训练的模型调用已有机器人能力，不必先从零训练视觉运动策略。

## 核心原理

作者报告通过临时界面接入机器人，语音指令驱动桌面动作，再由原控制系统解释动作。策展目录提供四路视角与积木入箱的二手索引，不作为独立实测。

## 流程总览

```mermaid
flowchart TD
  A["语音任务"] --> B["Skydive 观察操作界面"]
  B --> C["现有机器人控制器"]
  C --> D["实物状态回传"]
  D --> B
```

## 源码运行时序图

**不适用**：没有可供复现的官方运行入口。

## 工程实践

如复现，应固定初始布局和动作接口、记录每个请求与设备回执，分别测任务成功率、动作时间和人工干预。

## 局限与风险

原视频未独立取得；未发布专项控制代码、重复试验日志。一次作者报告不代表稳定成功率，不能把 5 Hz 当作统一硬件控制频率。

## 关联页面

- [OpenAI Skydive](./openai-skydive.md)
- [机器人智能体 Harness](../methods/robot-agent-harness.md)
- [机器人操作](../tasks/manipulation.md)

## 参考来源

- [原始资料归档](../../sources/blogs/tutor-intelligence-skydive-2026-12-26.md)

## 推荐继续阅读

- [官方入口](https://tutorintelligence.com/)
- [作者原帖](https://x.com/joshgruenstein/status/2132690652102037679)
