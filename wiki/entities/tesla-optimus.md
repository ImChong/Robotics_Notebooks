---
type: entity
tags: [hardware, humanoid, industry, tesla, data-collection, teleoperation]
status: complete
updated: 2026-11-15
summary: "Tesla Optimus：特斯拉人形机器人项目；曾大规模招聘 VR/外骨骼遥操作员采集示范；车队相机附带行人行为数据用于驾驶与感知。"
related:
  - ./humanoid-robot.md
  - ./figure-ai.md
  - ./1x-technologies.md
  - ./boston-dynamics.md
  - ../queries/humanoid-robot-data-collection-landscape.md
  - ../tasks/teleoperation.md
  - ../concepts/dexterous-hand-industry-core-players.md
sources:
  - ../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md
  - ../../sources/blogs/wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md
original: ../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md
---

# Tesla Optimus

**Tesla Optimus** 是特斯拉的 **通用人形机器人** 项目，与 **FSD 车队视觉数据** 共享部分「真实世界人类行为」数据叙事。LeoInAI Substack（2026-09）强调其 **VR + 外骨骼遥操作员**（报道约 **$50/h**）采示范，以及 **车辆相机** 附带行人轨迹数据——解释「回购/回流机器人做数据采集」的产业逻辑。

## 一句话定义

**用高薪 VR 遥操作把人类动作灌进 Optimus，同时整个特斯拉车队都在被动上传街道上的行人统计。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| FSD | Full Self-Driving | 特斯拉辅助驾驶/自动驾驶软件栈 |
| VR | Virtual Reality | 遥操作员沉浸界面 |
| IL | Imitation Learning | 示范数据主要训练范式 |
| VLA | Vision-Language-Action | Optimus 长期目标架构（公开表述演化中） |
| OEM | Original Equipment Manufacturer | 特斯拉兼整车与机器人 OEM |

## 为什么重要

- **反驳「政府回购 = 无商业需求」：** Substack 指出回购可能是 **采数闭环** 而非造假销量。
- **多源数据：** 车内多相机 + 机器人 teleop + 未来工厂场景。

## 核心信息

| 项 | 内容 |
|----|------|
| **采集** | VR/外骨骼 teleop 操作员（招聘新闻，以当时报道为准） |
| **驾驶数据** | 车队视频用于自动驾驶；附带 **行人行为** 统计 |
| **开源** | **未开源** 整机栈与数据集 |
| **演示** | 工厂/活动演示频繁；量产能力仍行业争议 |

## 机制与架构图

```mermaid
flowchart LR
    Teleop["VR + 外骨骼遥操作员 (报道约 $50/h)"] -->|"人类动作示范"| Train["策略训练 (IL 模仿学习 / 长期 VLA 目标)"]
    Fleet["特斯拉车队多相机 (FSD 视觉数据)"] -->|"附带行人行为统计"| Train
    Factory["工厂与演示场景反馈"] --> Train
    Train --> Optimus["Tesla Optimus 通用人形机器人 (整机栈与数据集未开源)"]
```

## 核心机制

Tesla Optimus：特斯拉人形机器人项目；曾大规模招聘 VR/外骨骼遥操作员采集示范；车队相机附带行人行为数据用于驾驶与感知。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

### 源码运行时序图

**不适用**：硬件产品或商业传感系统，公开资料中未提供开源控制固件、SDK 或可运行算法仓库。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [模仿学习](../methods/imitation-learning.md) — 延伸阅读，理解示范数据如何用于策略训练。
- [遥操作](../tasks/teleoperation.md) — 延伸阅读，理解操作员与机器人之间的控制接口。
- [人形机器人](./humanoid-robot.md)
- [1X Technologies](./1x-technologies.md)
- [人形数据采集地图](../queries/humanoid-robot-data-collection-landscape.md)

## 参考来源

- [LeoInAI Substack 摘录](../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md)

## 推荐继续阅读

- [humanoid-robot](./humanoid-robot.md)
- [figure-ai](./figure-ai.md)
