---
type: entity
tags: [dataset, tactile, bimanual, lerobot]
status: complete
updated: 2026-12-12
project_id: baai-vtla-dataset
project: https://huggingface.co/datasets/BAAI/VTLA_DATASET
summary: "天机 Syndexy 双臂平台的首批触觉操作示范，两个独立 LeRobot v2.1 子集共 434 条轨迹。"
related:
  - ../tasks/bimanual-manipulation.md
  - ../methods/robot-learning-data-pipelines.md
  - ../methods/behavior-cloning.md
original: ../../sources/datasets/baai-vtla-dataset.md
sources:
  - ../../sources/datasets/baai-vtla-dataset.md
---

# Vision-Tactile-Language-Action Dataset（北邮–智源视触语言动作数据）

## 一句话定义

北京邮电大学 Deeptouch Lab 与北京智源在配备视觉触觉相机的天机 Syndexy 上采集板卡装配和插销入孔示范；发布的是抽样数据，不是一个已评测的模型。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| VTLA | Vision-Tactile-Language-Action | 视觉、触觉、语言、动作数据 |
| FPS | Frames per Second | 视频帧率，本发布标记 30 fps |

## 为什么重要

视觉触觉图像提供夹爪接触细节；台面第三视角和双臂状态补充较大尺度的物体与机械臂运动。

## 核心原理

板卡装配 86 条、74,250 帧，重点记录右夹爪触觉；插销入孔 348 条、84,925 帧，重点记录左夹爪触觉。两份数据均为 30 fps，状态 56 维、动作 16 维，每个子集独有元数据、视频和表格。

```mermaid
flowchart LR
  A["Syndexy 双臂操作"] --> B["多相机及视觉触觉视频"]
  A --> C["机器人状态、动作和任务文本"]
  B --> D["独立的 LeRobot v2.1 子集"]
  C --> D
  D --> E["按子集验证相机与动作含义"]
```

## 工程实践

用各子集的元数据读取相机键与任务描述，再决定如何统一手侧和动作空间。不要凭同为 16 维就直接拼接于另一机体；先核对量纲、顺序、时间戳和控制接口。



## 重定向就绪度

**重定向就绪度：** 可按发布的 Syndexy 状态、动作与相机约定作为同机型训练输入；换本体时仍要明确动作含义、坐标和关节映射，未附通用重定向或真机验证。

## 局限与风险

CC BY 4.0；首批只覆盖两个任务，卡片未给跨机型或接触泛化成绩。视觉触觉画面不是标定过的力值；留出评估需独立设计，不能从训练数据量反推成功率。

## 关联页面

- [双臂操作](../tasks/bimanual-manipulation.md)
- [机器人学习数据流水线](../methods/robot-learning-data-pipelines.md)
- [行为克隆](../methods/behavior-cloning.md)

## 参考来源

- [一手资料核对](../../sources/datasets/baai-vtla-dataset.md)

## 推荐继续阅读

- [双臂操作](../tasks/bimanual-manipulation.md)
- [机器人学习数据流水线](../methods/robot-learning-data-pipelines.md)
- [行为克隆](../methods/behavior-cloning.md)
