---
type: entity
tags:
  - dataset
  - navigation
  - dialog
  - vln
status: complete
updated: 2026-10-20
summary: "家庭场景中人与人对话导航数据：2,050 段对话，7,000 余条穿插问答的导航轨迹。"
related:
  - ../overview/embodied-dataset-panorama-2026-10.md
  - ../tasks/vision-language-navigation.md
  - ../entities/habitat-sim.md
  - ../entities/matterport3d-simulator.md
sources:
  - ../../sources/datasets/dataset-cvdn.md
  - ../../sources/datasets/wechat-embodied-dataset-panorama-2026-10-19.md
original: ../../sources/datasets/dataset-cvdn.md
---

# CVDN（Cooperative Vision-and-Dialog Navigation）

## 一句话定义

**CVDN**：导航者向知道最短路径的“先知”提问、由其回答的人类对话导航数据集。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLN | Vision-and-Language Navigation | 视觉语言导航 |
| CVDN | Cooperative Vision-and-Dialog Navigation | 本数据集名称 |
| CoRL | Conference on Robot Learning | 会议 |

## 数据集速查

| 维度 | 速查 |
|------|------|
| 机构 | 华盛顿大学 |
| 时间 | 2019-07（CoRL 2019） |
| 许可证 | 文章未注明，以官方页为准 |
| 重定向就绪度 | 未评估：需按目标机器人形态核对动作与观测空间 |
| 规模 | 2,050 段对话；7,000 余条导航轨迹；83 个房屋扫描 |
| 环境 | 逼真家庭仿真环境 |
| 任务 | 基于对话历史的导航 |

## 为什么重要

- 研究如何利用更早的对话历史辅助导航决策，是对话式视觉导航的基础数据。

## 核心原理

人与人在线交互采集对话与轨迹，任务要求智能体结合目标与历史对话推断动作。

### 数据流水线

```mermaid
flowchart LR
  ENV["逼真家庭仿真环境 (83 个房屋扫描)"] --> INTER["人与人在线交互 (导航者提问 + 知晓最短路径先知回答)"]
  INTER --> DS["CVDN 数据集 (2,050 段对话 / 7,000 余条穿插问答导航轨迹)"]
  DS --> TASK["基于目标与对话历史的视觉语言导航 (VLN) 动作推断"]
```

## 源码运行时序图

**不适用**：本节点记录数据集本体规格、采集传感器配置、标注格式与使用许可，未伴随需独立编排的官方可运行策略/仿真源码实现（若含第三方引用工具链亦不冒充数据集本体源码）。

## 工程实践

| 项 | 说明 |
|----|------|
| 获取 | cvdn.dev 下载页（文章给出链接） |

## 局限与风险

- 房屋数量有限（83 个），泛化结论需谨慎（推测）。
- 本页事实主要转述自 2026-10-19 公众号综述，尚未逐条对照官方页；使用前以官方说明为准。

## 关联页面

- [具身数据集全景（85 项去重映射）](../overview/embodied-dataset-panorama-2026-10.md)
- [vision-language-navigation](../tasks/vision-language-navigation.md)
- [habitat-sim](../entities/habitat-sim.md)
- [matterport3d-simulator](../entities/matterport3d-simulator.md)

- [机器人导航与路径执行](../methods/robot-navigation-workflow.md)：对照导航目标、规划与执行。

## 参考来源

- [dataset-cvdn](../../sources/datasets/dataset-cvdn.md)
- [2026-10-19 公众号综述：全球 85 个具身智能数据集全景](../../sources/datasets/wechat-embodied-dataset-panorama-2026-10-19.md)

## 推荐继续阅读

- [官方数据页](https://cvdn.dev/)
