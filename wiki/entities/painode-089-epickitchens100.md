---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, dataset]
status: complete
updated: 2026-09-20
summary: "Egocentric video corpus useful for action understanding and embodied perception pretraining."
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/repos/pai_awesome_dataset_089_epic-kitchens-100.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_dataset_089_epic-kitchens-100.md
---

# EPIC-KITCHENS-100

**EPIC-KITCHENS-100** 收录于 awesome-physical-ai（natnew）**第 089/384** 条，分组 **Datasets**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Egocentric video corpus useful for action understanding and embodied perception pretraining.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| OXE | Open X-Embodiment | 跨本体轨迹语料参照 |
| IL | Imitation Learning | 演示数据驱动的模仿学习 |

## 为什么重要

- Egocentric video corpus useful for action understanding and embodied perception pretraining.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 089/384 |
| 分组 | Datasets |
| 来源清单 | natnew |
| 主链接 | <https://epic-kitchens.github.io/2021> |

## 核心原理

Egocentric video corpus useful for action understanding and embodied perception pretraining.

该条目在 Physical AI 清单中的角色是 **dataset**，分组 **Datasets**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://epic-kitchens.github.io/2021> |
| 开源核查 | 归档源自策展清单 `natnew/awesome-physical-ai @ 57063b6`；已核对 <https://epic-kitchens.github.io/2021> 主页可达 |
| 重定向就绪度 | **需人→机重定向**：第一视角人类视频，**无** 机器人关节 / 夹爪标签；用于感知预训练可直接消费，作动作监督须先做手姿与接触重定向（据清单与官方简介判断，以官方文档 / 数据卡为准） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

不适用：本页为 `awesome-physical-ai` 策展清单数据集条目索引（对应第一人称人类操作视频语料，不含直接可运行的策略训练框架），详情请见数据集官方主页。

## 机制与架构图

```mermaid
flowchart LR
    A["第一视角人类日常操作视频"] --> B["EPIC-KITCHENS-100 数据集 (natnew 089/384)"]
    B --> C["动作理解与具身感知预训练 (可直接消费)"]
    B --> D["机器人动作监督 (无关节 / 夹爪标签)"]
    D --> E["需先执行手姿与接触人机重定向"]
    C --> F["关联方向: VLA 与机器人操作"]
    E --> F
```

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)

- [视觉表征学习](../methods/visual-representation-learning.md)：了解视觉特征及下游任务。
- [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)：了解采集、同步与数据质量检查。

## 参考来源

- [`sources/repos/pai_awesome_dataset_089_epic-kitchens-100.md`](../../sources/repos/pai_awesome_dataset_089_epic-kitchens-100.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://epic-kitchens.github.io/2021>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://epic-kitchens.github.io/2021)
