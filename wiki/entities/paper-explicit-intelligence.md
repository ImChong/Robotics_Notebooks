---
type: entity
project_id: explicit-intelligence-2612-26639
tags: [paper, robot-use-agent, real2sim2real]
status: complete
updated: 2026-12-21
summary: "Chaser Robotics 将编码智能体移到离线开发环，真机用同一份经过孪生核验的参数化状态图规划轨迹、闭环纠偏并处理已知异常。"
arxiv: "2612.26639"
project: https://chaserrobotics.com/technical-overview/
institution: Chaser Robotics
original:
  - ../../sources/papers/explicit-intelligence-arxiv-2612-26639.md
  - ../../sources/sites/chaser-explicit-intelligence.md
sources:
  - ../../sources/papers/explicit-intelligence-arxiv-2612-26639.md
  - ../../sources/sites/chaser-explicit-intelligence.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/aspire.md
  - ../../roadmap/depth-agentic-robotics.md
---

# 显式智能：面向机器人部署的实时闭环代码策略 | Explicit Intelligence: Scaling Real-Time and Closed-Loop Code-as-Policies for Robot Deployments

[论文全文（arXiv v1）](https://arxiv.org/html/2612.26639v1) · [论文 PDF](https://arxiv.org/pdf/2612.26639v1) · [Chaser Robotics 官方技术说明与演示](https://chaserrobotics.com/technical-overview/)

## 一句话定义

让编码智能体在物理孪生里写、改、验技能，部署时由经过审批的状态图执行；大模型不在线写动作，但机器人仍在线感知、求解轨迹和纠错。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
| --- | --- | --- |
| CaP | Code as Policies | 以可审查的程序表达技能 |
| RSI | Recursive Self-Improvement | 人在环、由核验结果驱动的技能代码迭代 |
| IK | Inverse Kinematics | 为多个操作阶段求一致的机械臂构型 |
| LLM | Large Language Model | 开发时参与编写与修订，不在部署动作链中调用 |

## 为什么重要

在重复抓放里，离线写代码并不稀奇；更难的是让同一技能适应一组几何目标，并把执行中会遇到的失败留在可检查的分支里。

## 核心机制

- **先准备求解器，而不是先录好动作。** 货架技能接收“取货道、放入篮”和在线估计的物体、开口几何。程序计算八段路点，联合选底盘站位及同一逆解分支，检查全身间隙并生成时间参数化关节轨迹；不满足条件则拒绝。换目标只换输入，不换代码；这不等于泛化到任意货架、物体或姿态。
- **技能内纠偏，任务层选恢复。** 接近物体时，腕部图像更新位姿，报告的重算间隔为 0.1 秒。新轨迹从当前命令状态衔接，保持位置、速度及加速度连续，衔接失败才整体重规划。外层视觉监控仅报告异常，状态图依据证据和节点契约决定是否重试、退让或求援。没有持物证据，不能进入放置分支。
- **用孪生验证实际会部署的程序。** 场景图分别存渲染、规划、接触几何与物理属性。通过真机关节回放对比力矩、吸盘真空压力和图像，校正接触与指令到关节链；编码智能体读核验结果后修订代码，再由人批准。所谓 RSI 在此是改程序，不是部署时更新模型权重。

```mermaid
flowchart TD
  H["人工给照片、文字或 SOP"] --> A["离线编码智能体"]
  T["校准后的物理孪生与扰动范围"] --> C["执行并检查成功、碰撞和限位"]
  A --> S["参数化技能和状态图"]
  S --> C
  C -->|失败反馈| A
  C -->|通过并经人批准| D["真机部署同一程序"]
  G["任务目标和实时位姿"] --> P["在线几何规划与轨迹执行"]
  D --> P
  P --> F["腕部视觉反馈更新剩余轨迹"]
  F --> P
  P --> M["任务监控报告异常"]
  M --> R["状态图选预验证恢复或求援"]
  R --> P
```

## 实验与证据边界

| 场景 | 作者结果 | 如何读 |
| --- | --- | --- |
| 真机移动操作货架 | 同一程序覆盖 7 条货道 × 3 个篮 = 21 种目标；111 个记录请求的整段规划中位数 0.4 秒；连续抓放约 15 秒/次，对应 240 次/小时 | 规划时间不是抓放周期或电机控制频率；小时速率不是一小时产线验收记录 |
| 近距离闭环 | 在几何误差模型的 5% 条件下，40 mm 容差内预测值为开环 46%、闭环 98%；孪生 30 次接近中，30 mm 初始误差经纠偏后在 1.7 mm 内 | 46% 与 98% 不是两组真机成功率 |
| 孪生中新技能与迁移 | 一句提示加 2 轮修复洗碗机开门，约 30 万 token；狭窄入篮加手部照片的组为 5/5，仅文字 2/5，无指导 0/5；更高、更深的新货架在修订共享规划器后为 8/10 | 2–20 轮是论文概述，不是新技能的通用预算；新货架并非零修改 |
| 厨房长程任务 | 同一状态图编排 19 个子任务、复用 35 个原子技能，约 9.7 分钟 | 属于厨房孪生；不是厨房真机持续运行 |

## 对比：离线编写与在线执行

[ASPIRE](../methods/aspire.md) 强调从失败轨迹复用已验证的程序；Explicit Intelligence 更强调用物理孪生核验同一份待部署状态图，以及区分在线几何纠偏与任务级恢复。新目标不会中断当前执行（论文 §V-A）；0.1 秒纠偏也不是取消或急停的延迟。

## 结论

这项工作证明的是：在定义清楚的任务域内，可把大模型的开发成本与真机每次执行的延迟分开。

- 选型时先写清目标域和拒绝条件，再量未见目标与域外任务的表现。
- 验收时把规划延迟、单次执行周期、故障恢复和持续吞吐分别记录。
- 对比纯视觉估计或在线代理时，用同一工位、同一扰动集，避免把几何模型预测当成硬件测量。
- 复用技能时检查接触模型和传感器覆盖；程序化恢复仍不能替代独立的安全限位与现场验收。

## 工程实践

先选一个有限货架目标域，保留逐次规划耗时、拒绝原因和完整执行时间；再用传感噪声、丢件和被挡路径压力测试恢复分支。

## 局限与开放状态

### 源码运行时序图

不适用。截至 2026-12-21，未找到官方可运行实现、场景包或逐次日志；上图是根据论文整理的机制图，未独立复现。论文仍依赖冻结的位姿估计器，且未验证任意柔性物体、精细操作和学习型技能。

## 关联节点与继续阅读

- [Robot Agent Harness](../methods/robot-agent-harness.md)：技能契约、调度和恢复边界。
- [Agentic Robotics 纵深：2C](../../roadmap/depth-agentic-robotics.md)：离线编写、验证后再部署的执行范式。

## 参考来源

- [论文原文核对归档](../../sources/papers/explicit-intelligence-arxiv-2612-26639.md)
- [官方技术说明核对归档](../../sources/sites/chaser-explicit-intelligence.md)
