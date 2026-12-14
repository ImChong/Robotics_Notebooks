---
type: entity
project_id: 3d-coding-survey-2612-17181
arxiv: "2612.17181"
project: https://halley-lab.github.io/3d-coding/
tags: [paper, survey, cad, simulation, scene-generation, benchmark]
status: draft
updated: 2026-12-14
related:
  - ../methods/sim2real-transfer-workflow.md
  - ../methods/robot-simulation-scene-generation.md
original:
  - ../../sources/papers/3d-coding-survey-arxiv.md
sources:
  - ../../sources/papers/3d-coding-survey-arxiv.md
summary: "3D Coding 综述把 CAD、材质、关节与场景行为统一为宿主可执行的程序，并提出用留出的编辑干预检验生成物是否保留设计意图。"
---

# 3D 编码：基础、表示、方法、基准与应用 | 3D Coding: Foundations, Representations, Methods, Benchmarks, and Applications

## 一句话定义

这里的 3D Coding 不是压缩三维数据，而是让程序明确描述几何怎么建、材质怎么生成、物体如何运动。宿主软件执行程序后，才得到形状、外观或可交互状态。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
| --- | --- | --- |
| CAD | Computer-Aided Design | 计算机辅助设计 |
| IoU | Intersection over Union | 两个区域的交并比；不能代替关节或干涉检查 |
| MJCF | MuJoCo XML Configuration Format | MuJoCo 的模型与场景描述格式 |

## 为什么重要

静态图像看不出一个柜门的铰链是否绑在柜体上。把柜体搬走再开门，才能区分随柜体移动的局部关节与写死在世界坐标系的转轴。同样，机器人仿真需要验证碰撞、限位和接触，不能只验收渲染外观。

## 核心机制

综述区分八类程序表示：草图与矢量、实体构造、程序化几何与装配、外观与材质、关节与物理、场景与交互、动画与相机、世界状态与转移。任务既可生成或重建程序，也可编辑或抽取可复用的部件库。作者将执行反馈放在两个位置：训练时用于筛选数据或形成监督信号，推理时用于检查并修复候选程序。

## 评测：如何验收

§7.2 提醒比较时核对四件事：是否只在可执行样本上计分、是否获准额外查询目标、训练与测试是否共享母版、评分前是否消除了尺度和姿态误差。作者盘点的 71 套基准中有 65 套输出程序；只有 1 套对新推断出的程序做了部分反事实检查。50 个训练语料与 71 套基准均为综述统计，不是作者此次新发布的集合。

下图概括 §7.3 的提案，**不是源码时序图**。单独测程序可编辑性时，由测试器操作声明的参数或关节接口，不让模型重写；模型改代码应另列为智能体编辑能力。

```mermaid
flowchart LR
    A["记录执行率、开销与目标访问"] --> B["验证静态几何、拓扑和外观"]
    B --> C["声明预期行为、编辑接口与不变量"]
    C --> D["应用生成时未见的改动并重执行"]
    D --> E["检查改动是否达标及不变量是否漂移"]
```

## 对比与工程实践

把生成的柜体资产交给操作仿真前，可固定宿主版本，先按原状态验证能导入、能开关；再用未公开的柜体位姿或尺寸重跑，检查关节轴、门缝和碰撞体是否随父件变化。没有所声明的编辑接口或修改后无法执行，应算失败而非剔除；同时报告全样本与共同可执行样本的结果。§8.3 也把可执行物理代理与神经渲染分开：前者负责验证交互，后者可改善观测外观，两者都不单独保证真机迁移。

## 局限与风险

这不是统一模型或新排行榜。综述采用代表性文献抽样，验证通道由作者分类，未报告独立标注员一致性。通过某一组编辑干预不能证明任意物理属性正确；反事实测试自身也需要用故意出错的样例检验能否判错。配套仓是资源索引，没有为其构造运行时序。

## 结论

若资产后续要改尺寸、换材质或参与物理交互，优先验收可执行接口和编辑后的行为，再看静态相似度。

## 关联页面

- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)
- [Sim-to-Real 迁移工作流](../methods/sim2real-transfer-workflow.md)

## 参考来源

- [原文归档、版本及配套资源](../../sources/papers/3d-coding-survey-arxiv.md)
- [论文正文 §7.2–7.3 和 §8.3](https://arxiv.org/html/2612.17181v1)

## 推荐继续阅读

- [作者配套的 3D Coding 资源索引](https://github.com/Halley-Lab/Awesome-3D-Coding)
