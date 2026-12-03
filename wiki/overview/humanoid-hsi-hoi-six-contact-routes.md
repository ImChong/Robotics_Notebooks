---
type: overview
tags: [overview, survey, humanoid, loco-manipulation, contact-rich, force-control]
status: complete
updated: 2026-12-03
summary: "用六条技术路线区分人形机器人从哪里得到接触目标、怎样调力，以及如何根据观测与预测修正接触。"
original:
  - ../../sources/blogs/wechat_embodied_ai_lab_hsi_hoi_contact_routes_2026-12-03.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_hsi_hoi_contact_routes_2026-12-03.md
related:
  - ../tasks/loco-manipulation.md
  - ../concepts/whole-body-control.md
  - ../concepts/contact-rich-manipulation.md
  - ../methods/direct-force-feedback-control.md
  - ./loco-manip-contact-technology-map.md
  - ../entities/paper-virgo-2611-35328.md
  - ../entities/paper-omnicontact-humanoid-loco-manipulation.md
  - ../entities/paper-loco-manip-161-077-skillblender.md
  - ../entities/paper-ctrl-f.md
  - ../entities/paper-haic.md
---

# 人形机器人全身接触：HSI 与 HOI 六条技术路线 | Whole-Body Contact in Humanoids: Six HSI/HOI Approaches

## 一句话定义

场景交互聚焦怎样借环境支撑身体，物体交互聚焦怎样让物体按目标受力和运动。人形机器人的全身控制要同时处理两者：例如托箱上台阶时，脚下支撑变化也会限制双臂对箱子的操作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| HSI | Human–Scene Interaction | 在人形机器人语境下借用来描述身体与场景交互 |
| HOI | Human–Object Interaction | 在此用于描述身体与可操作物体的交互 |
| WBC | Whole-Body Control | 协调多接触、躯干和四肢执行任务 |
| MPC | Model Predictive Control | 从当前状态反复求解短时动作计划 |
| CoP | Center of Pressure | 压力中心，不能仅由总法向力判定 |

## 为什么重要

可达只是第一关。扶台伸手时，支撑点的摩擦和关节余量决定能否维持姿态；推门时，门的约束和反力又会改变机器人的平衡。最好把「接触目标怎么来」「接触建立后怎样稳住」「下一次如何修正」分开设计，再核对这些接口能否闭环。

## 核心原理与流程

| 路线 | 接触问题与常见接口 | 代表案例与证据边界 |
|---|---|---|
| 交互示范模仿 | 从示范提取部位、时序、相对运动和物体轨迹；重定向时保留接触关系，不照抄人体关节角。贴合不等于切向静止。 | [VIRGO](../entities/paper-virgo-2611-35328.md) 将参考跟踪专家蒸馏为感知策略；[SceneBot](../entities/paper-scenebot.md) 代表带场景接触标签的路线。 |
| 接触规划与全身执行 | 明确支撑序列或碰撞瞬间目标，先判可达性、摩擦与执行余量，再交给全身控制或运动策略。 | [Leaning Over](https://arxiv.org/abs/2611.19100) 以环境支撑扩展伸手范围；[OmniContact](../entities/paper-omnicontact-humanoid-loco-manipulation.md) 表示接触序列；[PoolBot](../entities/paper-poolbot.md) 是仿真站位和击球联合规划案例。 |
| 任务驱动强化学习 | 用物体结果、平衡和代价定义回报，也可用进展奖励、参考动作或中间重置减少长程探索负担。 | [PACE（乒乓球）](https://engineering.purdue.edu/cdesign/wp/pace/) 将物理预测用于训练信号；[DoorMan](../entities/paper-doorman-opening-sim2real-door.md) 用中间训练状态覆盖接触后阶段。 |
| 通用技能基座与任务适配 | 上层可选技能、改参考、分配逐关节权重或学习残差；实际能改多少，取决于接口和支撑约束。 | [SkillBlender](../entities/paper-loco-manip-161-077-skillblender.md) 用子目标和关节混合权重组合既有技能。 |
| 接触力、柔顺与触觉反馈 | 力目标规定施力，柔顺性规定受力后的运动响应；总法向力相同不代表压力中心、剪切或滑移风险相同。 | [Ctrl-F](../entities/paper-ctrl-f.md) 明确对指定接触部位下发三维力；[WT-UMI](../entities/paper-loco-manip-07-wt-umi.md) 把分布式触觉采集与力监督接入操作。 |
| 状态估计、动力学适配与后果预测 | 用历史推断当前状态、用实测响应校正模型或动作，再从同一状态比较候选动作的未来结果。三步输出不可互换。 | [HAIC](../entities/paper-haic.md) 代表物体状态估计；[POINT（网球）](https://arxiv.org/abs/2611.36413) 代表多候选击球时机评估；[WB-RSI](../entities/paper-wb-rsi.md) 提供用世界模型规划和主动感知的邻近实例。 |

```mermaid
flowchart LR
    T["任务目标与当前支撑"] --> A["示范重定向、显式规划或任务策略"]
    A --> K["技能与全身控制：接触部位、时序、目标力"]
    K --> R["执行：身体支撑与物体运动互相影响"]
    R --> S["观测：本体、力觉、触觉和物体状态"]
    S --> C["估计当前状态、校正执行偏差"]
    C --> P["比较候选动作的短时后果"]
    P --> A
```

该图是阅读与设计框架，不表示六条路线必须按顺序串联。

## 工程实践

- **先定接触契约。** 根据[人形移动操作](../tasks/loco-manipulation.md)的工况明确参与部位、参考坐标系、进入/退出事件和允许滑移，分别给出支撑与操作目标。
- **接着测反馈。** 沿法向和切向单独核查力与位移，按[直接力反馈](../methods/direct-force-feedback-control.md)的接口记录目标值、实测、压力中心偏移与超限事件；不要把接触发生率当成力控通过率。
- **最后再测预测。** 让相同初态走多条候选，在同样的传感器及复位条件下比较接触后果。分别统计接触完成率、物体目标误差、失稳/中断与推理延迟。

## 局限与风险

- 六类是作者对方法的组织方式，并非互斥分类，也没有统一排名。同一系统可能同时使用模仿、强化学习和反馈。
- 抽查案例的一手来源不等于复现实验；文章还列出其他候选，本文未为每个缩写单独核定身份、发布状态或统一评测条件。
- 技术路线不能代替安全验收。真机需另核限力、停止与恢复、地面/物体条件以及人体附近的作业边界。

## 关联页面

- [Whole-Body Control](../concepts/whole-body-control.md) · [接触丰富操作](../concepts/contact-rich-manipulation.md) · [人形移动操作纵深路线](../../roadmap/depth-loco-manipulation.md)
- [Loco-Manip 接触五段链路](./loco-manip-contact-technology-map.md)：这篇按系统阶段组织，与按控制问题划分的六路互补。

## 参考来源

- [具身智能研究室文章归档与一手资料索引](../../sources/blogs/wechat_embodied_ai_lab_hsi_hoi_contact_routes_2026-12-03.md)

## 推荐继续阅读

- [Leaning Over](https://arxiv.org/abs/2611.19100) 和 [Ctrl-F](https://arxiv.org/abs/2611.05507)：比较「求接触规划」与「下发接触力」两个不同接口。
