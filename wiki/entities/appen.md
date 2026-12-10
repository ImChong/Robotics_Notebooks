---
type: entity
tags: [data-labeling, egocentric, public-company, appen]
status: complete
updated: 2026-11-15
summary: "Appen（ASX: APX）：全球 AI 训练数据商；管理层称 egocentric 采集商品化加速，差异化在人类质检与指令–图像一致性筛选。"
related:
  - ./innodata.md
  - ./micro1.md
  - ../queries/humanoid-robot-data-collection-landscape.md
sources:
  - ../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md
original: ../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md
---

# Appen

**Appen**（澳交所：**APX**，悉尼）是全球 **AI 训练与后训练数据** 供应商之一。LeoInAI Substack（2026-09）引用其管理层对 **egocentric 物理操作数据** 的三段分工：**采集（商品化）→ 人类质检/过滤 → 仿真描述**。

## 一句话定义

**当 egocentric 视频采集遍地开花，Appen 押注「人类判断数据有没有用」比「再多拍一小时」更值钱。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| APX | Appen ASX ticker | 澳交所代码 |
| OCR | Optical Character Recognition | 历史自动驾驶标注对照 |
| IL | Imitation Learning | 机器人数据下游 |
| QA | Quality Assurance | 核心差异化环节 |
| Sim | Simulation | 仿真任务描述型训练数据 |

## 为什么重要

- 为Appen研究与工程实践提供明确的方法基线、系统边界与可复现参考。
- 与知识库中相关控制、表征及评测体系交叉印证，便于横向比较优劣与适用前提。

## 核心信息

| 项 | 内容 |
|----|------|
| **采集** | 人体佩戴相机采集 manipulation 数据——赛道拥挤 |
| **质检** | 指令集与画面一致性、质量过滤；LLM 预筛 + 人工 |
| **仿真** | 让人在仿真环境描述机器人应完成任务 |
| **对照** | [Figure 发布的数据集](./figure-ai.md) 亦依赖大规模 egocentric |

## 机制与架构图

```mermaid
flowchart LR
  Cap["1. 采集（人体佩戴相机采集 egocentric 操作数据）"] --> QA["2. 人类质检与过滤（LLM 预筛 + 人工核验指令与画面一致性）"]
  QA --> Sim["3. 仿真任务描述（在仿真环境描述机器人应完成任务）"]
  Sim --> IL["下游模仿学习（IL）训练数据"]
```

## 核心机制

Appen（ASX: APX）：全球 AI 训练数据商；管理层称 egocentric 采集商品化加速，差异化在人类质检与指令–图像一致性筛选。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [Innodata](./innodata.md)
- [Micro1](./micro1.md)
- [人形数据采集地图](../queries/humanoid-robot-data-collection-landscape.md)
- [机器人学习数据管线 · Robot Learning Data Pipelines](../methods/robot-learning-data-pipelines.md)：反映具身数据管线中从第一视角采集、人工质检过滤到仿真任务描述的数据治理分工。
- [Imitation Learning (IL, 模仿学习)](../methods/imitation-learning.md)：其经过指令与画面一致性筛选的 egocentric 操作数据主要供给下游机器人模仿学习训练。

## 参考来源

- [LeoInAI Substack 摘录](../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md)

## 推荐继续阅读

- [innodata](./innodata.md)
- [micro1](./micro1.md)
