---
type: entity
tags:
  - hardware
  - mobile-manipulation
  - data-collection
  - vlm
  - library
  - stanford
  - toyota-research
status: complete
updated: 2026-11-15
summary: "Scanford：Stanford+TRI 的 RPDF 图书馆盘点机器人（Franka FR3+TidyBot++），东亚图书馆两周扫 2103 书架；VLM+RAG 自动标注；未开源。"
related:
  - ./paper-scanford-robot-powered-data-flywheel.md
  - ../concepts/data-flywheel.md
  - ../tasks/manipulation.md
  - ../queries/humanoid-robot-data-collection-landscape.md
original:
  - ../../sources/sites/scanford.md
sources:
  - ../../sources/sites/scanford.md
  - ../../sources/papers/scanford_robot_powered_data_flywheel_arxiv_2511_19647.md
---

# Scanford（图书馆盘点机器人）

**Scanford** 是 [Robot-Powered Data Flywheel](./paper-scanford-robot-powered-data-flywheel.md) 框架在 **斯坦福东亚图书馆** 的野外实例：移动操作平台沿书架通道扫描，用 **VLM + 图书馆目录 RAG** 识别中/日/韩书脊标题与索书号，并借 catalog 自动策展训练数据以持续微调感知模型。

## 一句话定义

**带相机的移动机械臂在真实图书馆过道里扫书架——既帮馆员盘点，又把 VLM 最缺的「脏、多语言、破损标签」图像自动标好喂回模型。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RPDF | Robot-Powered Data Flywheel | 本文所属的持续数据–模型闭环框架 |
| VLM | Vision-Language Model | 书脊识别与标注的核心感知模型 |
| RAG | Retrieval-Augmented Generation | 用 sectional catalog 约束 VLM 书候选 |
| RGB-D | RGB + Depth | 腕部 RealSense D435 观测 |
| ADA | Americans with Disabilities Act | 过道宽度约束（≥36 in）影响平台选型 |
| LiDAR | Light Detection and Ranging | 底座 L2 用于过道居中与漂移校正 |

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | Stanford；Toyota Research Institute |
| **平台** | Franka FR3 + TidyBot++ 移动底座（宽约 21 in） |
| **传感** | 腕部 Intel RealSense D435；底座 Unitree L2 LiDAR |
| **控制** | 预定义货架高度序列；每停前进 0.3 m；LiDAR 平面拟合校正漂移 |
| **部署** | 2 周、10 天 × 4 h；**2103** 书架；**26** 次人工干预（<5 min/次） |
| **开源** | **未开源**（[项目页](https://scanford-robot.github.io/) 无代码仓） |

## 为什么重要

- Scanford：Stanford+TRI 的 RPDF 图书馆盘点机器人（Franka FR3+TidyBot++），东亚图书馆两周扫 2103 书架；VLM+RAG 自动标注；未开源。

## 核心原理与机制：机制与架构图

```mermaid
flowchart LR
    Platform["Franka FR3 + TidyBot++ 移动底座 (宽约 21 in)"] --> Control["预定义货架高度序列 + 每停前进 0.3 m"]
    Lidar["底座 Unitree L2 LiDAR"] -->|"平面拟合校正漂移"| Control
    WristCam["腕部 RealSense D435 (RGB-D)"] --> VLM["VLM 识别中/日/韩书脊标题与索书号"]
    Catalog["图书馆目录 (Sectional Catalog RAG)"] -->|"约束候选书目"| VLM
    VLM -->|"自动标注脏/破损/多语言图像"| Dataset["RPDF 策展训练数据"]
    Human["人工干预 (26 次, <5 min/次)"] -->|"异常兜底"| Dataset
    Dataset -->|"持续微调感知模型"| VLM
```

## 工程实践

- **部署与复用边界：** 该节点当前无可独立执行的官方源码入口；工程对照应结合原文公开协议、评测条件与关联组件核验。

### 源码运行时序图

**不适用**：硬件产品或商业传感系统，公开资料中未提供开源控制固件、SDK 或可运行算法仓库。

## 局限与风险

- **局限与风险：** 本条目基于当前可公开访问的一手资料与策展归档编译，具体参数、接口开放度与长期维护状态仍以官方后续发布为准。

## 关联页面

- [RPDF 论文页](./paper-scanford-robot-powered-data-flywheel.md) — 框架、实验与 OCR 外溢
- [Data Flywheel](../concepts/data-flywheel.md) — 概念层飞轮
- [人形数据采集地图](../queries/humanoid-robot-data-collection-landscape.md) — 产业对照（遥操作/可穿戴等）
- [Auto-labeling Pipelines (自动化标注流水线)](../methods/auto-labeling-pipelines.md)：Scanford 利用 VLM 结合图书馆目录 RAG 自动标注真实场景下多语言与破损书脊图像，构建持续微调的数据飞轮。
- [Loco-Manipulation (移动操作)](../tasks/loco-manipulation.md)：该系统将 Franka FR3 机械臂与 TidyBot++ 移动底座集成在真实图书馆通道中，完成了长时程移动扫描与采集任务。

## 参考来源

- [Scanford 项目页](../../sources/sites/scanford.md)
- [arXiv:2511.19647 摘录](../../sources/papers/scanford_robot_powered_data_flywheel_arxiv_2511_19647.md)

## 推荐继续阅读

- <https://scanford-robot.github.io/>
