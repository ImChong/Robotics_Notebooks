---
type: entity
project_id: robodeploy-0
project: https://www.midcentury.xyz/blog/robodeploy-0
tags: [benchmark, robotics, manipulation, sim2real]
status: complete
updated: 2026-12-16
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/sim2real-transfer-workflow.md
  - ../tasks/manipulation.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
sources:
  - ../../sources/sites/midcentury-robodeploy-0.md
original:
  - ../../sources/sites/midcentury-robodeploy-0.md
summary: "Midcentury 用五项工厂和数据中心工作流，在双臂真机和两种仿真时钟下对比机器人智能体、VLA 与 WAM 的完成率、节拍和失败阶段。"
---

# RoboDeploy-0：工业机器人部署评测 | Benchmarking Robot Deployment on Industrial and Data Center Tasks

## 一句话定义

RoboDeploy-0 将企业合作方希望自动化的五项真实工作流程重建为双臂实验工位，比较同一批模型在物理机器人、推理暂停的同步仿真和推理期间不停的异步仿真中的表现。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| LLM | Large Language Model | 通过工具下发控制的语言模型智能体 |
| VLA | Vision-Language-Action | 从视觉与语言输入生成动作的模型 |
| WAM | World Action Model | 联合建模世界变化与机器人动作的模型 |

## 为什么重要

成功率高不一定能部署：传送带不停，推理变慢就会错过目标；即使拆箱后所有板子都在桌上，也可能在倾倒途中损坏。该评测同时观察完成结果、整段耗时与关键接触，帮助区分「做完」和「按工艺做完」。

## 核心机制

报告使用双六自由度 I2RT YAM、平行夹爪与三台同步 RealSense 相机，以 Isaac Sim 6.2 重建工位。任务是传送带取罐、螺栓分类、转盘取杯、插网线和电路板拆箱。榜单用限时内确认完成的比例，另用视频和遥测检查碰撞、抓持和决策失败，每次复核只归一个主要失败原因。

```mermaid
flowchart LR
    A["合作方工作流与第一视角记录"] --> B["双臂工位与五项任务"]
    B --> C["真机：物体持续运动"]
    B --> D["异步仿真：推理不暂停"]
    B --> E["同步仿真：推理暂停"]
    C --> F["完成率、整段用时、失败复核"]
    D --> F
    E --> F
```

## 工程实践

- **真机榜单：** Astra 6.2 为 48%，Gemini 4 Neon 为 36%，Dream-1 为 28%；统计的是本报告五项任务。Astra 插网线任务得 30%，转盘取杯却为 0%；Fable 5.2 在转盘任务真机为 100%，异步仿真为 0%。模型路线不能替代逐任务验收。
- **3.25 个百分点不是全体模型的误差。** 该数是 LLM 智能体异步仿真 22.00% 减真机 18.75%，按模型与任务等权，真机未评分项按零计。同一口径下，螺栓分类差 +40 点，转盘取杯差 −20 点；正负误差会抵消。
- **把时钟与节拍写进验收表。** 传送带任务上，LLM 智能体在同步仿真为 26.25%，异步为 11.25%。在转盘真机上，Fable 中位用时 35.1 分钟，Dream-1 为 5.0 分钟；中位数覆盖成功和失败，不是成功回合节拍，也不是纯模型推理延迟。

## 局限

报告写的是 3,000 次**计划**试验，不当成已完成数量。只有五个任务和这一套双臂工位，输入深度的可用性还随配置变化。作者指出 Dream-1 部分被计为传送带通过的录像里有罐子侧躺，和两罐直立的公开任务条件存在张力。公开博客和榜单不是独立评测复现包；仿真环境开源列为后续计划，未核实可运行源码和试验原始日志。

## 关联页面

- [具身智能体评测](../methods/embodied-agent-benchmarking.md)：把完成、耗时、失败类型分开报告。
- [Sim2Real 迁移流程](../methods/sim2real-transfer-workflow.md)：逐任务做仿真与真机对账，避免总均值掩盖差异。
- [机器人操作](../tasks/manipulation.md)：接触、抓持、插接与双臂配合需要独立验收。
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：四层具身评测选型与 sim↔real 校准决策链。

## 参考来源

- [Midcentury 官方发布与交互榜单](https://www.midcentury.xyz/blog/robodeploy-0) · [原文核对归档](../../sources/sites/midcentury-robodeploy-0.md)

## 推荐继续阅读

先看原文 Scoring，再切换 Comparing LLM Agents 的真机和异步数据；最后对照 Timing 的整段计时定义，判断分数是否能回答实际工位的节拍问题。
