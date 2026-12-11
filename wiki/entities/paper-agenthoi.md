---
type: entity
project_id: agenthoi
arxiv: "2612.07435"
project: https://agenthoi.github.io/
status: complete
updated: 2026-12-11
summary: "在冻结的全身行为基础模型上，用仿真验证并保存新的接触交互程序，无需为每项新技能重训控制器。"
related:
  - ../methods/agentic-manipulation-policies.md
  - ../tasks/loco-manipulation.md
sources:
  - ../../sources/papers/agenthoi.md
original: ../../sources/papers/agenthoi.md
---

# AgentHOI：为冻结的全身控制器扩展交互技能｜A Promptable Agentic Framework for Robust Humanoid-Object Interaction

## 一句话定义

在冻结的全身行为基础模型上，用仿真验证并保存新的接触交互程序，无需为每项新技能重训控制器。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| BFM | Behavior Foundation Model | 可用多种提示调用的行为基础模型 |
| FB | Forward-Backward | 学习身体和物体的共享潜表示 |
| PD | Proportional-Derivative | 将策略的关节目标转换成关节控制 |

## 为什么重要

由国防科技大学与 Honor Robotics Team 合作。作者名单、通讯作者与机构见[一手资料归档](../../sources/papers/agenthoi.md)。

区分了两种适应：低层控制器不更新，上层靠更换和组合经验证的技能程序扩展任务。

## 核心机制

1. 用无动作标签的 LAFAN1 / OmniRetarget 状态序列和物理仿真，构建身体与物体联合的 FB 表示。奖励、目标状态和运动片段可投影进同一潜空间。
2. 冻结策略和反向表征。低层使用本体状态、上一动作、正运动学关键点与物体位姿，在 50 Hz 输出 29 关节目标给 PD。
3. 未命中技能库时，从当前场景状态初始化仿真副本。智能体组合已有组件与新奖励，生成带条件守卫的潜变量程序；预先固定的物理验收器通过开发状态后才允许入库。

## 流程总览

```mermaid
flowchart LR
  A[任务与当前状态] --> B{技能库命中}
  B -->|是| C[按状态守卫执行程序]
  B -->|否| D[从当前状态生成仿真副本]
  D --> E[组合潜变量程序]
  E --> F{固定物理验收}
  F -->|未通过| E
  F -->|通过| C
  C --> G[冻结策略输出关节目标]
```

## 评测与对比

表 II 四项留出仿真任务平均 79.0%；分阶段奖励与单一奖励对照为 69.9% 和 65.9%。12 次技能搜索有 9 次通过开发验收并入库；未入库时的最佳候选也计入留出测试，79.0% 不是入库率。另一个 Rack-4 仿真，方法放好 34/40 个箱子，完整任务 5/10 次，基线分别为 60% 和 1/10 次。

## 与其他工作对比

与只调单一奖励的对照不同，AgentHOI 允许不同阶段切换潜变量；论文也单列固定程序的基线。

## 源码运行时序图

**不适用。** 2026-12-11 复核作者项目页，代码仍标为待发布，未确认公开可运行的官方实现。

## 工程实践

预先冻结物理成功判据；按开发布局、留出布局和真机分开报告，以免将候选搜索用掉的场景算成泛化。

## 局限与风险

论文 §IV-E 和图 1、5 区分了两类真机演示：智能体在仿真中验收并登记的新程序用于上下两层搁板搬放；搬运、无物舞蹈、起身和按提示改变持箱高度等演示则调用已有潜变量组件，由状态机组织。论文还展示目标更新、失败后重抓和受人工干扰后的恢复。

箱体和骨盆位姿由 200 Hz 动捕测量。真机结果是演示，不是与表 II 的 79.0% 同口径的实机成功率，也不验证纯视觉端到端或实机在线学习。

## 结论

复现时先固定验收器，分开记录入库率、留出任务成功率与真机结果。

## 关联页面

- [智能体操作策略](../methods/agentic-manipulation-policies.md)
- [移动操作](../tasks/loco-manipulation.md)

## 参考来源

- [一手资料与核对记录](../../sources/papers/agenthoi.md)
- [论文 v1](https://arxiv.org/html/2612.07435v1) · [PDF](https://arxiv.org/pdf/2612.07435v1) · [作者项目与演示](https://agenthoi.github.io/)

## 推荐继续阅读

对照[算法 1 与表 II](https://arxiv.org/html/2612.07435v1) 查看候选搜索和留出试验，再看 [§IV-E 真机演示](https://arxiv.org/html/2612.07435v1#S4.SS5)。
