---
type: entity
project_id: open-x-simulation
project: https://open-x-simulation.com/
status: complete
updated: 2026-12-09
tags: [dataset, simulation, manipulation, robot-learning, cross-embodiment]
summary: "Open X-Simulation 公开征集各实验室的机器人操作仿真轨迹，拟共同制定动作语义、成功标签和数据溯源的统一规范；尚未核实公开数据。"
original: ../../sources/sites/open-x-simulation.md
sources:
  - ../../sources/sites/open-x-simulation.md
related:
  - ../methods/robot-learning-data-pipelines.md
  - ./paper-open-x-embodiment.md
  - ./paper-simscale-agentic.md
---

# Open X-Simulation：机器人操作仿真轨迹聚合计划 | Open X-Simulation: A Large-Scale Unified Simulation Dataset for Robot Learning

## 一句话定义

Open X-Simulation（OXS）是一个正在征集贡献的多实验室协作项目。它拟统一不同模拟器与机器人形态的操作轨迹，使已有数据能被其他团队用来训练或微调策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| OXS | Open X-Simulation | 跨实验室的仿真轨迹协作项目 |
| OXE | Open X-Embodiment | 聚合多实验室真机示范的数据与 RT-X 研究，本项目引用的先例 |
| VLA | Vision-Language-Action | 视觉、语言及动作建模，是统一轨迹可能支持的训练方向之一 |

## 为什么重要

把文件转成同一种格式只是[数据管道](../methods/robot-learning-data-pipelines.md)的第一步。相同维度的动作，可能分别表示关节角、末端增量或低层控制目标；标为成功的回合也可能使用不同判据。OXS 把动作语义、成功标签和来源列为共建标准的重点。官网未给出字段级定义或跨模拟器可直接互换的证据。

## 核心原理与流程

- **范围：** 征集仿真操作数据，不设最低规模，接受不同模拟器和实验室自研模拟器。Isaac、PyBullet、单臂、双臂、移动操作、灵巧手和人形是官网所列示例，不是实际已发布覆盖清单。
- **目标：** 共同定义轨迹表示，至少让动作意义、任务成功标签和原始数据来源明确；再用于联合训练、策略微调或训练更大模型。
- **阶段：** 首页把意向登记标为对外征集，预检、提交、核验、署名确认仍标为待公告；页面同时标注登录暂不可用。没有验证或提交任何账户与数据。

```mermaid
flowchart LR
    A["不同实验室的仿真操作轨迹"] --> B["意向登记：本体、模拟器、规模、任务"]
    B --> C["计划：预检与数据提交"]
    C --> D["计划：核验动作语义、成功标签及来源"]
    D --> E["目标：统一轨迹用于训练或微调"]
```

## 对照与发布状态

| 一手项目 | 当前定位 |
|---|---|
| [Open X-Embodiment / RT-X](paper-open-x-embodiment.md) | 聚合真实机器人示范，已有论文、数据和跨本体实验；不能用它代替 OXS 的仿真资产或结果。 |
| [SimScale](paper-simscale-agentic.md) | 通过生成任务资产和扩展示范来产出仿真数据，有个案式 Sim-to-Real 证据；OXS 侧重不同团队的既有数据如何组合。 |
| OXS | 项目征集与规范设计。官网未链接独立论文、可下载数据、正式 schema、数据许可、验证工具或基线结果。 |

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

在规范发布前，可先为自己的数据保留原始动作定义、参考坐标系和单位、采样频率、成功条件、模拟器及资产版本、生成方式和许可。它们是接入准备建议，不是 OXS 已发布的必填字段。先验证同一回合在原环境可以解读和重放，再考虑跨域对照。

**源码运行时序图：不适用。** 尚未核实开发者发布适配器、数据验证器或训练实现；上图是官方征集路线与后续目标，并非可执行时序。

## 局限与风险

目前无法判断汇集规模、授权是否允许再分发、不同环境成功定义如何对齐，或统计上是否改善真机表现。统一轨迹格式不等于跨模拟器动力学一致。本次只核对公开资料，未登录、报名、下载或上传数据。

## 参考来源

- [Open X-Simulation 官方征集页归档](../../sources/sites/open-x-simulation.md)

## 关联页面

- [机器人学习数据管道](../methods/robot-learning-data-pipelines.md)
- [Open X-Embodiment / RT-X](paper-open-x-embodiment.md)
- [SimScale](paper-simscale-agentic.md)
- [具身数据纵深路线](../../roadmap/depth-embodied-data.md)

## 推荐继续阅读

- [OXS 官网及征集状态](https://open-x-simulation.com/)
- [Open X-Embodiment 原论文](https://arxiv.org/abs/2310.08864)
