---
type: entity
project_id: yytime-physical-alignment-2026-12-08
project: https://mp.weixin.qq.com/s/PizL2c_F5FyWn6peR_Rlnw
tags: [article, physical-alignment, robotics, code-as-policy, control]
status: complete
date: 2026-12-08
updated: 2026-12-08
summary: "YY时间提出用物理条件变化与实测结果，检验基础模型的语言、图像、程序和动作是否保留相同任务约束；区分直接动作生成和离线生成、本地执行的控制程序。"
original:
  - ../../sources/blogs/wechat_yytime_physical_alignment_2026-12-08.md
sources:
  - ../../sources/blogs/wechat_yytime_physical_alignment_2026-12-08.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../methods/robot-control-architecture.md
  - ../methods/embodied-agent-benchmarking.md
  - ../concepts/embodied-three-layer-control-architecture.md
  - ./embodied-first-exam.md
  - ./paper-gap-graph-as-policy.md
  - ./paper-pai-2209-07753-codeaspolicies.md
---

# 基础模型的物理对齐 / Physical Alignment of Foundation Models

## 一句话定义

YY时间提出：物理对齐不是让模型对同一动作给出相似的文字和图像，而是让语言、图像、程序和动作保留同一任务所需的物理信息，并在物理条件改变后仍与真实测量一致。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| GPA | General Physical Alignment | 作者对跨不同机器人形态和接触结构的物理对齐构想 |
| VLA | Vision-Language-Action | 从视觉、语言及其他观测生成动作的模型 |
| WAM | World-Action Model | 联合建模未来观测或状态与动作的一类模型 |

## 为什么重要

模型能写出看起来正确的动作说明，不代表它能控制载荷、满足接触约束或处理意外。文章区分「大模型直接输出动作」和「大模型生成控制程序，再由本地控制器高频执行」：后者改变控制器的开发方式，但并未消除执行层。应分别测量生成时延、本地控制时序，以及超出程序适用范围后的恢复时延。

## 核心机制

作者设想以同一交互过程为基础，让模型既可输出动作，也可通过 Code as Policy 生成程序。两条路径只需在任务结果和关键物理约束上等效，不必逐点复现同一条关节轨迹。接触、几何和任务进度等信号可以用作监督；是否真能提升泛化，要靠物理干预与实测复验。

```mermaid
flowchart TD
    A["同一任务目标、观测与物理条件"] --> B["共享交互表征（研究设想）"]
    B --> C["直接预测动作"]
    B --> D["生成控制程序"]
    D --> E["检查接口和约束，验证后本地执行"]
    C --> F["记录任务结果、时延与约束是否满足"]
    E --> F
    F --> G["改变可观测物理条件，比较两路响应与实测"]
    G --> H["保留可检查的失败、修订和结果用于后训练"]
```

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

- **对照要测物理变化。** 例如用外观相同、质量不同的杯子，在提供必要观测后检查接触建立、运动和防洒约束是否合理。观察不到的质量差异不能当作模型必定可直接推断的输入。
- **用同一验收口径比较两种输出。** 固定硬件、观测权限和扰动范围，分开记录任务是否完成、关键约束是否满足、生成和运行各花多久、异常后多久恢复。除了成功轨迹，保留条件变化、无效程序与修订结果。
- **训练与运行分开。** [Pixel Code Policy](https://arxiv.org/abs/2611.40331) 的生成程序可在执行时不调用神经网络，但程序来自专家示范和编码智能体，不是零示范或每次现场即时生成。

## 局限

本文是研究议程，不是 GPA 模型或统一基准。会议观察、模型发展速度和成本估算属于作者叙述，不作为独立实测数据。模拟可暂停和真机连续运行的成本不可直接对比；结构、接口或仿真检查也不自动构成现实安全保证。本文没有可复现源码，流程图描述的是论证和评测思路，不是运行时序图。

## 关联页面

- [智能体机器人操作策略](../methods/agentic-manipulation-policies.md) · [机器人控制架构](../methods/robot-control-architecture.md) · [具身三层控制架构](../concepts/embodied-three-layer-control-architecture.md)：区分程序生成、现场决策和低层执行。
- [具身智能体评测](../methods/embodied-agent-benchmarking.md) · [Embodied First Exam](./embodied-first-exam.md)：区分有无特权观测、能否暂停，以及仿真和真机。
- [Code as Policies](./paper-pai-2209-07753-codeaspolicies.md) · [Graph-as-Policy](./paper-gap-graph-as-policy.md)：代码或带数据依赖的图结构是可检查的输出形式，但不是物理正确性的证明。

## 参考来源

- [作者文章及全文核对归档](../../sources/blogs/wechat_yytime_physical_alignment_2026-12-08.md)

## 继续阅读

- [Embodied First Exam 官方协议](https://www.embodied-first-exam.ai/blogs/first-exam/)：对照不同的可见信息及执行约束。
- [Pixel Code Policy 项目](https://jianghanxiao.github.io/pixel-code-policy/index.html)：观察程序生成与本地执行的分工。
