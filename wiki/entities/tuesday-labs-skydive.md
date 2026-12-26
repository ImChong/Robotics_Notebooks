---
type: entity
project_id: tuesday-labs-skydive
project: https://tuesdaylabs.com/
status: complete
updated: 2026-12-26
tags: [tuesday-labs, agentic-robotics, mobile-manipulation]
summary: "Tuesday Labs 创始人报告用办公室安防摄像头和陌生的控制面板，让 Skydive 尝试 Voxel 垃圾分类。"
original: ../../sources/blogs/tuesday-labs-skydive-2026-12-26.md
sources:
  - ../../sources/blogs/tuesday-labs-skydive-2026-12-26.md
related:
  - ./openai-skydive.md
  - ../methods/robot-agent-harness.md
  - ../tasks/loco-manipulation.md
---

# Tuesday Labs Voxel：通过办公室摄像头操作机器人

## 一句话定义

Tuesday Labs 创始人报告用办公室安防摄像头和陌生的控制面板，让 Skydive 尝试 Voxel 垃圾分类。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| GUI | Graphical User Interface | 机器人操作面板 |
| RUA | Robot-Use Agent | 使用机器人能力的智能体 |
| RGB | Red Green Blue | 普通彩色视频 |

## 核心信息

| 字段 | 内容 |
|---|---|
| 机构 | 家居机器人公司（Tuesday Labs） |

## 为什么重要

摄像头与操作接口可以来自异构系统；机器人操作的语义规划与运动执行反馈必须分开验收。

## 核心原理

根据作者陈述，安防画面进入电脑使用模型，模型在现有控制面板产生操作，Voxel 执行并改变环境。具体抓取和底盘控制实现未披露。

## 流程总览

```mermaid
flowchart TD
  A["办公室安防视频"] --> B["Skydive"]
  B --> C["Voxel 控制界面"]
  C --> D["机器人执行"]
  D --> A
```

## 源码运行时序图

**不适用**：没有可供复现的官方运行入口。

## 工程实践

应测在新布局下的分拣分类、成功放入目标垃圾桶、碰撞次数和干预，而不是只确认机器人移动。

## 局限与风险

原视频未独立核对；不能宣称办公室自主巡检或垃圾分类完成。未见专项代码、权重、任务日志。

## 关联页面

- [OpenAI Skydive](./openai-skydive.md)
- [机器人智能体 Harness](../methods/robot-agent-harness.md)
- [移动操作](../tasks/loco-manipulation.md)

## 参考来源

- [原始资料归档](../../sources/blogs/tuesday-labs-skydive-2026-12-26.md)

## 推荐继续阅读

- [官方入口](https://tuesdaylabs.com/)
- [作者原帖](https://x.com/make_robot_go/status/2133093693548539976)
