---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "通过提示与高层函数库托底，让模型把意图翻译成约定好的机器人函数；不是语言模型直接控制关节。"
project_id: chatgpt-robotics
arxiv: "2306.17582"
code: "https://github.com/microsoft/PromptCraft-Robotics"
original:
  - ../../sources/papers/shenlan-course-chatgpt-robotics.md
sources:
  - ../../sources/papers/shenlan-course-chatgpt-robotics.md
related:
  - ../concepts/llm-robotics-control-interfaces.md
  - ../methods/agent-planning-feedback.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# 微软 ChatGPT for Robotics：语言到机器人 API / ChatGPT for Robotics: Design Principles and Model Abilities

## 一句话定义

通过提示与高层函数库托底，让模型把意图翻译成约定好的机器人函数；不是语言模型直接控制关节。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| API | Application Programming Interface | 受约束的机器人函数接口 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["任务指令与工程师给定 API"]
  N1["生成候选代码"]
  N2["人或环境检查"]
  N3["受控验证"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

原文给出多种案例和 PromptCraft；是可行性案例，不是统一、可直接比较的通用机器人成功率排行榜。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

生成的程序持续调用感知 API 不等于语言模型每步都接收反馈。§3.3.2 Habitat 才把对象极坐标文本逐步回传模型，动作受限为距离和转角；§6 指出大多数示例对语言模型是开环的。

## 局限与风险

作者 [PromptCraft 固定仓](https://github.com/microsoft/PromptCraft-Robotics/tree/c75f0ee492aeb98c81beb5bff78369f05a2741f0) 的 AirSim 演示代码会直接执行从模型输出提取的 Python；这里没有运行它，也不把示例当作带正式审批或隔离的真机接口。

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

生成代码不应直接获得真机权限；先校验允许动作、状态新鲜度和失败退出。

## 关联页面

- [VLA](../methods/vla.md)：用于和生成计划或高层代码的接口分工对照。
- [llm-robotics-control-interfaces](../concepts/llm-robotics-control-interfaces.md)
- [agent-planning-feedback](../methods/agent-planning-feedback.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-chatgpt-robotics.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
