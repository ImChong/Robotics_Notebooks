---
type: entity
project_id: real2simhub-awesome-real2sim
project: https://github.com/Real2SimHub/Awesome-Real2Sim
status: complete
updated: 2026-12-04
tags: [real2sim, literature-map, simulation, evaluation, pku]
summary: "Real2SimHub 官方研究地图，按交付物组织从现实观测构造可运行仿真的方法，以及各自的基准与评价。"
original:
  - ../../sources/repos/real2simhub-awesome-real2sim.md
sources:
  - ../../sources/repos/real2simhub-awesome-real2sim.md
related:
  - ./paper-real2simlab.md
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/engineering-simulation-workflow.md
  - ../concepts/simulation-evaluation-infrastructure.md
---

# Awesome-Real2Sim：现实到仿真研究地图 | Awesome-Real2Sim: A Research Map of Real-to-Simulation

## 一句话定义

Real2SimHub 维护的研究目录，以「交付了什么能运行的东西、如何验证」组织论文、基准和数据。它不是 Real2SimLab 的评测结果表，也不是同名的 [Awesome-Real2Sim2Real](awesome-real2sim2real.md)。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| R2S | Real-to-Simulation | 从现实观测构造可交互或可运行的仿真 |
| USD | Universal Scene Description | 有些场景与资产方法的交付格式 |
| MJCF | MuJoCo XML Format | MuJoCo 模型定义，可用于资产或场景交付 |
| JSON | JavaScript Object Notation | 研究地图上游条目和分类的存储格式 |

## 为什么重要

名称中都带 Real2Sim 的研究，有的辨识一件物体的动力学，有的输出整个场景或一个可运行程序。先按任务要求找交付物，再比较证据，能避免把外观重建结果当成可训练或可测接触的环境。

## 核心机制与流程

```mermaid
flowchart LR
    A["候选研究"] --> B["先区分方法、基准、数据、综述与相邻方向"]
    B --> C["按交付物归类：物性、资产、场景、程序或学习式模拟器"]
    C --> D["标注输入、构建方式、物理范围和评测口径"]
    D --> E["从实验报告核对交付物可用性与复验边界"]
```

物性孪生还区分从真实运动辨识参数，和直接赋予参数。仅由文字或仿真数据构建环境的工作可列入相邻方向，不同于以真实观测为输入的核心方法。基准另区分提交可运行仿真、回答或预测、生成视频，以及直接评测模拟器本身。

## 源码运行时序图

这里运行的是研究地图生成器，不是机器人物理模拟。

```mermaid
sequenceDiagram
    participant B as scripts/build.py
    participant D as data/*.json
    participant C as 分类与引用校验
    participant R as README、SVG 和站点
    B->>D: 读取研究条目、分类及机构资料
    B->>C: 校验条目并按类别分组
    B->>R: 生成目录、地图和浏览页
    B->>R: 检查模式对照现有生成结果
```

## 工程实践

- 找 [场景生成](../methods/robot-simulation-scene-generation.md) 方法时，筛查是否真的可执行，是否有接触、运动或物性证据，再核对作者的交付物链接。
- 选择 [工程仿真工作流](../methods/engineering-simulation-workflow.md) 或 [Real2SimLab](paper-real2simlab.md) 时，先按基准的输入、评测器和输出契约确认能否接入，不用地图收录代替运行验收。
- 固定提交有 290 条记录：163 项核心方法、23 项相邻方向、54 个基准、25 个数据集、25 篇综述。计数是这次快照，并非长期产品规格。

## 局限与风险

按类别与标签可以导航，不能据此推断结果可复现、许可可商用或不同基准分数可直接比较。地图根未见独立许可证；复用时分别核对公开内容、图件和外链项目的许可。

## 结论

用地图选交付物与验证协议，用 Real2SimLab 跑已接入的评测；两者是互补工具。

## 关联页面

- [Real2SimLab](paper-real2simlab.md)
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)
- [工程仿真工作流](../methods/engineering-simulation-workflow.md)
- [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)
- [具身大模型评测基准选型闭环](../overview/hub-embodied-eval-benchmark.md)

## 参考来源

- [官方地图仓库与固定版本归档](../../sources/repos/real2simhub-awesome-real2sim.md)

## 推荐继续阅读

- [Real2SimHub 社区主页](https://real2simhub.github.io/)
