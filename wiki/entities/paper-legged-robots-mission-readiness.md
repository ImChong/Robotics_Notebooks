---
type: entity
project_id: legged-robots-mission-readiness-review-2026
doi: "10.1126/scirobotics.aej8964"
original_url: https://www.science.org/doi/10.1126/scirobotics.aej8964
venue: Science Robotics 2026
institutions: [kaist, eth]
tags: [paper, review, legged, locomotion, humanoid, autonomy, mission-readiness, kaist, eth]
status: complete
updated: 2026-12-25
summary: "KAIST RaiLab 与 ETH Zürich RSL 的 Science Robotics 综述将足式机器人从单项技能与任务推进至在资源限制、不确定性与失败下维持或恢复使命可行性的系统，提出软硬件协同设计、移动操作、环境改造、导航与多机协作五条方向。"
original:
  - ../../sources/papers/legged_robots_mission_readiness_scirobotics_2026.md
sources:
  - ../../sources/papers/legged_robots_mission_readiness_scirobotics_2026.md
related:
  - ./paper-legged-robots-advances-challenges.md
  - ../tasks/loco-manipulation.md
  - ../concepts/multi-robot-collaboration.md
  - ../methods/robot-navigation-workflow.md
  - ../methods/robot-agent-harness.md
  - ../concepts/affordance.md
  - ../concepts/humanoid-whole-body-thermal-management.md
  - ../overview/humanoid-hardware-101-technology-map.md
---

# 足式机器人未来十年：从运动能力到使命就绪系统（Legged robots for the next decade: From locomotion to mission-ready systems）

[Science Robotics 正式全文](https://www.science.org/doi/10.1126/scirobotics.aej8964) · [DOI:10.1126/scirobotics.aej8964](https://doi.org/10.1126/scirobotics.aej8964) · [出版社 PDF 入口](https://www.science.org/doi/pdf/10.1126/scirobotics.aej8964)

## 一句话定义

**Mission readiness（使命就绪）** 是机器人在明确的使命类别和运行包络内，即使出现不确定性、资源消耗或故障，仍能维持或恢复剩余任务可行性的系统能力。它要求的不只是能走、能抓，而是能验证结果、管理能力余量并继续完成相互依赖的工作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| RL | Reinforcement Learning | 可训练运动/全身接触能力的学习路线 |
| IL | Imitation Learning | 利用示范和保持交互关系的重定向 |
| MPC | Model Predictive Control | 面向动力学、接触与动态避障的规划/控制 |
| SEA | Series Elastic Actuator | 弹性执行器，例示机械柔顺 |
| LiDAR | Light Detection and Ranging | 主动调整传感器视点以降低感知不确定性 |
| CTDE | Centralized Training with Decentralized Execution | 多机学习中集中训练、分布式执行 |

## 为什么重要

机器人可以通过每个单独技能的基准测试却不能完成整个使命：例如前一个搬运任务完成但热容量、剩余电量或通行条件已经不允许下一个任务。作者把研究焦点放在能力如何传递到任务、任务如何反馈真实结果、任务之间如何共享资源，而非只提高单项成功率。

| 核心信息 | 内容 |
| --- | --- |
| 类型 | Science Robotics Review，十周年特刊，Vol.11 Issue 121 |
| 日期 | 2026-12-23 |
| 机构 | 韩国科学技术院（KAIST）RaiLab、苏黎世联邦理工学院（ETH Zürich）Robotic Systems Lab |
| 作者 | Hyeongjun Kim、Moonkyu Jung、Filip Bjelonic、Andrei Cramariuc、Ioannis Dadiotis、Victor Klemm、Choongin Lee、Marco Hutter、Jemin Hwangbo；后两位通讯作者 |
| 证据 | 正式 HTML 全文、五张图图注及91项参考文献列表核对；概念性研究路线，不是单个新系统或开源策略 |

## 核心原理

### 1. 三层接口：技能、任务、使命

| 层 | 输入（来自上层） | 负责的决策 | 输出（反馈到上层） |
| --- | --- | --- | --- |
| Mission：使命 | 运营目标与运行包络，包括资源和人机安全约束 | 任务依赖顺序、优先级、资源分配、允许风险，失败重排 | 面向运营者的使命状态、恢复或剩余可行性证据 |
| Task：任务 | 优先级、预算、约束、可接受失败风险 | 依据场景和完成条件选择、组合、调整技能与验收结果 | 任务状态、剩余资源 |
| Skill：技能 | 意图效果、运动及作用力边界 | 参数化闭环动作或信息获取，局部反馈与恢复 | 可行性余量、实际结果、证据 |

这三个角色由功能区分，不指定固定 Hz 或网络结构。调整视角可以是技能；若任务明确要求获取盲区信息并有完成条件，它也可以成为任务。不同层不靠仅表示 success/fail 的旗标，而需要明示能力、约束及证据。图1提示接口的字段是代表性例子，不是已发布 API。

### 2. 五个研究方向相互提供能力

| 方向 | 主要技术问题 | 对后续任务的价值 |
| --- | --- | --- |
| 硬件—控制协同设计 | 结构强度/疲劳、热、电池、母线、电机与全身动力学联合建模；用经过验证的降阶模型做控制/估计 | 预测负载和剩余能力，避免眼前任务耗尽后续所需资源 |
| 移动操作 | 上肢可辅助支撑和恢复，下肢可调整基座/平衡以便操作；多种接触方式、任意接触位置、接触时序、规划柔顺度 | 向任务层报告实际可行的运动/力边界、目标对象变化 |
| 环境改造与可供性验证 | 若目标超出当前操作范围，改变环境布局或角色；以接触、承载等证据验证支撑/可达性 | 不仅避障，还能主动使未可行任务变得可行，保留验证条件 |
| 不确定性导航 | 主动选择视角、几何+语义+接触属性地图、动态障碍的场景约束与预测、时效/可信度 | 维持任务所需地点的可达性，必要时等待、探测或重新规划 |
| 多机器人协作 | 支援综合而非仅分配现有能力；物理接触/力分配、异构感知、分层共享记忆、通信中继 | 创造队友缺少的能力，并在成员能耗、通信、负载和故障变化时调整角色 |

图2–5分别示意上肢与下肢协同、环境支撑验证、导航不确定性以及团队物理和信息基础设施。这些图是研究情景说明，不能当成本文完成的新硬件试验。

### 3. 使命级闭环（按 Fig.1 与结语归纳）

```mermaid
flowchart TD
    M["使命目标、任务依赖、资源和安全约束"] --> T["场景任务规划与完成条件"]
    T --> S["选择技能及运动/力边界"]
    S --> W["闭环物理交互或信息采集"]
    W --> V{"实际效果及能力余量是否满足条件"}
    V -->|满足| R["记录证据、资源消耗、更新任务状态"]
    V -->|未满足| F["反馈可行性边界及失败原因"]
    F --> Q["评估等待、恢复、重排或环境/协作支援"]
    Q --> T
    R --> E{"使命条件、剩余任务可行性"}
    E -->|剩余任务可行| M
    E -->|剩余任务不可行| Q
    E -->|全部条件已验收| K["使命完成"]
```

下行传递意图和限值，上行传回物理效果与资源剩余。图中重排/验收为本库基于作者框架的逻辑概括，并非文章公布的实现。

## 工程实践

可把结构化的使命执行验收加入现有控制栈（本库建议，不是作者提供的字段定义）：

- **任务前：** 固定运行包络、预期效果、期限、能量和持续负载余量，区分不能越过的安全约束与可重新优化的性能目标。
- **技能层：** 记录目标、实际达到量、稳定/力/热等余量、观测质量、失败原因和证据来源。把仿真条件与真实传感、执行器约束分开，保留外部保护接管。
- **任务后：** 不仅判断目标完成，还更新后续任务所需的位置、物体状态、资源和可达性。允许恢复、换任务路径或终止；不把机器人一次无故障展示等同于持续可靠。

例：巡检机器人携带负载到指定工位，目标不仅是到达工位；应记录剩余电量、关节温度、传感信心、绕行/接管及最终巡检证据，确认还能按约束完成剩余工位。物理安全、真实工况及验收阈值必须由独立验证定义。

## 技能级与使命级评测口径对比

**本文没有新跑统一基准或训练策略。** 作者引用既有工作举例：

- Ref.8：RAIBO2 单次充电42.195 km，为不同论文的机器人续航与系统设计成果，不是该 Review 的使命成功率。
- Ref.87：两个耦合四足的分布式控制，一步通信延迟下对照集中控制、计算量约少70%；不代表任意多机系统可降低同等计算量。
- 接触条件控制、交互保持重定向以及主动感知/支撑探测、队伍角色分配均是多种独立研究；具体实验环境与数字须回各原文。

作者建议新的使命层评价同时报告**验证后的完成情况、资源开销、人工干预、故障恢复后是否继续执行**，并保留单项技能指标；未规定统一评价公式、阈值、开源统一评测套件。

## 结论

- 从单项技能到使命不是简单串联，关键是每个任务成功后，剩余任务仍具备可行资源和条件。
- 软硬件协同设计需要把可使用能力余量反馈给上层，而不是只看峰值性能。
- 物理可供性需要接触证据、适用范围、时效，视觉语义提供候选而非最终承载依据。
- 多机协作需要为同伴创造缺少的物理或信息能力，不能仅做子任务分配。
- 用冻结使命条件和可复核的失败/恢复证据评价可靠性，避免把演示成功率当作部署成熟度。

## 局限与风险

这是研究路线综述，无统一训练网络、明确张量 I/O、推理频率或原始实验记录。Fig.1 是接口原则；Fig.2–5 是概念示意而非已实现系统。没有随文可运行源码，**源码运行时序图不适用**。出版社网页本次可访问全文（Free access），直接 PDF 请求超时，不声称取得或验证 PDF 二进制。引用研究未在此任务逐篇精读或复现。

## 关联页面

- [Small drones（同刊 Viewpoint）](paper-small-drones-embodied-autonomy.md)：民用与科学应用中具身自主的系统约束、研究证据和责任边界。

- [2026 年 7 月 Frey 等足式综述](paper-legged-robots-advances-challenges.md)：同刊不同研究，五柱全景与使命就绪框架互补。
- [Loco-Manipulation](../tasks/loco-manipulation.md) — 腿臂协调与接触技能。
- [机器人导航工作流](../methods/robot-navigation-workflow.md) — 场景路径更新与实际到达证据。
- [Robot Agent Harness](../methods/robot-agent-harness.md) — 技能接口、执行验收与恢复。
- [可供性](../concepts/affordance.md) — 语义候选与物理验证。
- [人形全身热管理](../concepts/humanoid-whole-body-thermal-management.md) · [人形硬件技术地图](../overview/humanoid-hardware-101-technology-map.md) — 整机持续能力与资源预算。
- [多机器人协作](../concepts/multi-robot-collaboration.md) — 物理支援与信息共享。
- 纵深路线：[Agentic Robotics](../../roadmap/depth-agentic-robotics.md) · [移动操作](../../roadmap/depth-loco-manipulation.md) · [导航](../../roadmap/depth-navigation.md) · [硬件设计](../../roadmap/depth-humanoid-hardware-design.md) · [多机协作](../../roadmap/depth-multi-robot-collaboration.md)。

## 参考来源

- [Science Robotics 正式全文研读归档](../../sources/papers/legged_robots_mission_readiness_scirobotics_2026.md)

## 推荐继续阅读

- [Frey 等：Advances, challenges, and opportunities for legged robots](https://doi.org/10.1126/scirobotics.aee0787)
