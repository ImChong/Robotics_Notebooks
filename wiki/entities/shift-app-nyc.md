---
type: entity
tags: [data-collection, egocentric, service, microagi, new-york]
status: complete
updated: 2026-11-15
summary: "Shift（shiftapp.nyc）：MicroAGI 旗下纽约免费家政，换取保洁员第一人称清洁录像；匿名化后授权给机器人/AI 实验室。"
related:
  - ./micro1.md
  - ../queries/humanoid-robot-data-collection-landscape.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md
original: ../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md
---

# Shift（shiftapp.nyc）

**Shift**（<https://www.shiftapp.nyc/>）是 **MicroAGI** 推出的消费者服务：在纽约为住户提供 **免费专业保洁**，保洁员佩戴 **头载相机** 录制第一人称清洁过程；平台 **匿名化** 后向机器人公司与 AI 实验室 **授权数据**，用数据收入补贴清洁成本。

## 一句话定义

**用「免费保洁」换家里真实杂物环境下的 egocentric 操作录像——把家政变成机器人训练数据流水线。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| POV | Point of View | 第一人称视角录像 |
| PII | Personally Identifiable Information | 平台声称自动模糊人脸/证件等 |
| IL | Imitation Learning | 数据主要训练用途 |
| AGI | Artificial General Intelligence | MicroAGI 品牌语境 |
| NYC | New York City | 首发运营城市 |

## 为什么重要

- **数据即补贴：** 公开报道称上线后 **数千预约**；证明消费者愿用隐私换免费服务。
- **非受控环境：** 相对实验室 staging，真实公寓 clutter 对家务机器人更难复现。
- **与 Figure Index 对照：** [Figure AI](./figure-ai.md) 众包用户自拍；Shift 用 **专业保洁员 + 统一头戴设备**。

## 核心信息

| 项 | 内容 |
|----|------|
| **运营方** | MicroAGI（德国 AI 研究实验室旗下） |
| **模式** | 免费保洁 ↔ 第一人称录像授权 |
| **隐私** | 声称自动模糊 PII；需用户在场授权录制 |
| **扩展** | 媒体报道计划进入 SF/London 等；品类含 plumbing/cooking |
| **开源** | 商业平台；数据 **不公开** |

## 机制与架构图

```mermaid
flowchart LR
    User["纽约住户 (预约免费保洁并授权录制)"] --> Cleaner["专业保洁员 + 统一头戴相机 (POV 录像)"]
    Cleaner -->|"采集真实杂物环境清洁视频"| Platform["Shift 平台 (MicroAGI)"]
    Platform -->|"自动模糊人脸/证件等 PII 匿名化"| Data["匿名化第一人称操作数据 (不公开)"]
    Data -->|"数据授权 (用于 IL 训练)"| Labs["机器人公司与 AI 实验室"]
    Labs -->|"数据授权收入"| Subsidy["补贴免费保洁服务成本"]
    Subsidy --> User
```

## 核心机制

Shift（shiftapp.nyc）：MicroAGI 旗下纽约免费家政，换取保洁员第一人称清洁录像；匿名化后授权给机器人/AI 实验室。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

### 源码运行时序图

**不适用**：硬件产品或商业传感系统，公开资料中未提供开源控制固件、SDK 或可运行算法仓库。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [人形数据采集地图](../queries/humanoid-robot-data-collection-landscape.md)
- [Micro1](./micro1.md) — 另一数据标注/质检叙事
- [Manipulation](../tasks/manipulation.md)：Shift 在真实家庭杂物环境中采集的第一人称清洁操作视频，主要服务于家务机器人操作能力的训练。
- [Imitation Learning (IL, 模仿学习)](../methods/imitation-learning.md)：其通过免费保洁换取的匿名化 POV 录像，可作为机器人模仿学习策略训练的真实世界演示数据源。

## 参考来源

- [LeoInAI Substack 摘录](../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md)

## 推荐继续阅读

- <https://www.shiftapp.nyc/>
