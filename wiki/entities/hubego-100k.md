---
type: entity
tags: [paper, dataset, egocentric, imu, robot-learning]
status: complete
updated: 2026-12-12
project_id: hubego-100k
arxiv: "2611.21938"
project: https://huggingface.co/datasets/HubLabs/HubEgo-100K
summary: "Hub Data Release 3 公布累计 30,120 小时头戴 RGB 和 IMU；预印本 v1 只对应第一批 10,124 小时。"
related:
  - ../methods/macrodata-egocentric-hand-action.md
  - ../methods/robot-learning-data-pipelines.md
original: ../../sources/papers/hubego-100k-arxiv-2611-21938v1.md
sources:
  - ../../sources/papers/hubego-100k-arxiv-2611-21938v1.md
---

# HubEgo-100K: In-the-Wild Egocentric Video of Skilled Work for Robot Learning（真实作业第一视角数据）

## 一句话定义

HubEgo-100K 收集真实作业场所与家庭中的人类第一视角视频和同步惯性数据，提供语言、动作步骤标注与 LeRobot／MCAP 载体，不包含可直接发给机器人关节或末端的控制命令。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| RGB | Red, Green, Blue | 头戴相机彩色视频 |
| IMU | Inertial Measurement Unit | 惯性传感器数据 |
| MCAP | MCAP File Format | 多模态时间序列文件容器 |

## 为什么重要

工作场景中的工具、物体状态和子任务顺序可以用于学习表征或建立先验；把人类动作转为可执行机器人动作，还需单独对齐与验证。

## 核心原理

头戴手机采集 1080p、30 fps 视频与原生惯性信号；发布提供逐帧对齐的 IMU 和原生高频流。v1 论文报告 10,124 h、72,754 段、12,227 位参与者；2026-12-08 卡片的第三批新增约 10,007 h，累计公布 30,120 h、216,372 段、24,333 人，100K 是计划规模。

```mermaid
flowchart LR
  A["参与者头戴手机：视频和惯性传感器"] --> B["质检和隐私处理"] --> C["分段及模型生成的文本标签"]
  C --> D["LeRobot v3／MCAP 和元数据"] --> E["第一视角预训练或离线分析"]
```

## 工程实践

读取数据卡的传感器频率与间隙标记，对齐后的每帧值与原生流区分使用。按参与者或场景做拆分以减少跨集合的近重复；数据申请获准后才取文件。



## 重定向就绪度

**重定向就绪度：** 头戴 RGB 与 IMU 是人体信号，不随数据提供机器人关节命令或跨形态映射；直接用于机器人控制训练前需要额外推断与验证。

## 局限与风险

数据卡标注 CC BY 4.0 并实行申请访问；机器生成的 timed subtasks 未逐条人工复核。论文 v1 补充资料记录了隐私处理与数据协议，不是跨机器人实机成功率研究。

## 关联页面

- [第一视角手部动作学习](../methods/macrodata-egocentric-hand-action.md)
- [机器人学习数据流水线](../methods/robot-learning-data-pipelines.md)

## 参考来源

- [一手资料核对](../../sources/papers/hubego-100k-arxiv-2611-21938v1.md)

## 推荐继续阅读

- [第一视角手部动作学习](../methods/macrodata-egocentric-hand-action.md)
- [机器人学习数据流水线](../methods/robot-learning-data-pipelines.md)
