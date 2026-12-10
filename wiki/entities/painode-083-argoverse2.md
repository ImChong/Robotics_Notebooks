---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, dataset]
status: complete
updated: 2026-12-10
summary: "High-quality motion-forecasting and 3D tracking datasets for real-world embodied prediction tasks."
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/repos/pai_awesome_dataset_083_argoverse-2.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_dataset_083_argoverse-2.md
---

# Argoverse 2

**Argoverse 2** 收录于 awesome-physical-ai（natnew）**第 083/384** 条，分组 **Datasets**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

High-quality motion-forecasting and 3D tracking datasets for real-world embodied prediction tasks.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| OXE | Open X-Embodiment | 跨本体轨迹语料参照 |
| IL | Imitation Learning | 演示数据驱动的模仿学习 |

## 为什么重要

- High-quality motion-forecasting and 3D tracking datasets for real-world embodied prediction tasks.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 083/384 |
| 分组 | Datasets |
| 来源清单 | natnew |
| 主链接 | <https://www.argoverse.org/av2.html> |

## 核心原理

High-quality motion-forecasting and 3D tracking datasets for real-world embodied prediction tasks.

该条目在 Physical AI 清单中的角色是 **dataset**，分组 **Datasets**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://www.argoverse.org/av2.html> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |
| 数据模态 | **环视 + 立体相机 RGB、激光雷达点云、高精地图**；运动预测子集为目标轨迹 + 矢量地图（据官方简介，以官方文档 / 数据卡为准） |
| 重定向就绪度 | **不适用**：车载运动预测 / 3D 跟踪标注，**无** 机器人关节或手姿字段；可作感知与轨迹预测预训练语料，不能重定向成本体动作（据清单与官方简介判断，以官方文档 / 数据卡为准） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 机制与架构图

```mermaid
flowchart LR
    A["多传感器与地图输入: 环视与立体相机 RGB / 激光雷达点云 / 高精地图"] --> B["Argoverse 2 数据集 (natnew 083/384)"]
    B --> C["3D 跟踪与运动预测子集 (目标轨迹 + 矢量地图)"]
    C --> D["具身预测感知与轨迹预测预训练"]
    C --> E["重定向限制: 无机器人关节或手姿字段 (不适用本体动作重定向)"]
```

## 源码运行时序图

**不适用**：该条目在 `awesome-physical-ai` 清单中属于基准榜单、教材书籍、开源社区、企业/实验室机构、学术会议、课程、数据集或期刊目录条目，未绑定独立可运行的程序源代码仓库。

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)
- [Robot Visual Perception · 机器人视觉感知流程](../methods/robot-visual-perception.md)：提供真实道路环境下的多传感器与 3D 追踪标注数据，可用于训练和评估机器人视觉感知流程。
- [机器人学习数据管线 · Robot Learning Data Pipelines](../methods/robot-learning-data-pipelines.md)：作为大规模运动预测与 3D 追踪语料，可接入机器人学习数据管线以生成时空对齐的训练样本。

## 参考来源

- [`sources/repos/pai_awesome_dataset_083_argoverse-2.md`](../../sources/repos/pai_awesome_dataset_083_argoverse-2.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://www.argoverse.org/av2.html>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://www.argoverse.org/av2.html)
