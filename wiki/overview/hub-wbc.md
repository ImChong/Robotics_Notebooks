---
type: overview
tags: [hub, hub-wbc, whole-body-control, humanoid, balance, tsid]
status: complete
updated: 2026-12-12
original:
  - ../../sources/notes/node-health-inbound-2026-12-12-r26.md
summary: "全身控制（WBC）知识链汇总：质心/接触约束下的层级 QP、TSID/HQP 与 CBF 安全过滤，衔接 MPC 与 RL 策略的执行层。"
---

# 全身控制 WBC（知识链汇总）

> **知识链汇总**：本页是相关概念/方法的统一入口；对应策展纵深见图谱 [路线视图](../../docs/graph.html?depth=classical-control) 与 [路线页](../../roadmap/depth-classical-control.md)。

## 一句话定义

**Whole-Body Control（WBC）** 在浮基人形/移动操作机器人上，同时满足 **平衡、接触、关节限位与任务优先级**，把高层目标转成可执行的全身关节/力矩指令。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBC | Whole-Body Control | 全身约束下的任务/力分配 |
| TSID | Task-Space Inverse Dynamics | 任务空间逆动力学 WBC 框架 |
| HQP | Hierarchical Quadratic Programming | 层级 QP 优先级控制 |
| CBF | Control Barrier Function | 安全集不变性约束 |
| CLF | Control Lyapunov Function | 稳定性/收敛性 Lyapunov 约束 |

## 为什么重要

- **人形是欠驱动浮基系统**：单任务 IK 不够，必须协调脚、手、躯干。
- **RL 策略的「执行壳」**：很多学习策略输出参考，由 WBC 保证可行与安全。
- **loco-manip 交汇点**：行走与操作共享同一动力学与接触约束。

## 经典理论线（Sentis–Khatib）

人形 **模型-based WBC** 的系统化叙述通常从下列节点读起（2026-09-15 ingest）：

```mermaid
flowchart LR
  osf["Khatib 1987\nOperational Space"]
  ijhr["IJHR 2004\nWhole-Body Dynamic Behavior"]
  icra["ICRA 2006\nHuman Environments Framework"]
  sw["ControlIt!\nWBOSC 软件"]
  osf --> ijhr --> icra --> sw
```

| 节点 | 角色 | 详情页 |
|------|------|--------|
| 理论源头 | 操作空间运动/力统一 | [OSF 1987](../entities/paper-operational-space-formulation.md) |
| 系统化起点 | 约束–任务–姿态三层优先级 | [IJHR 2004](../entities/paper-khatib-sentis-ijhr-2004-whole-body-dynamic-behavior.md) |
| 代表性论文 | 人类环境人形 WBC 框架 | [ICRA 2006](../entities/paper-sentis-khatib-icra-2006-whole-body-control-framework.md) |
| 开源软件 | WBOSC ROS 中间件 | [ControlIt!](../entities/controlit.md) |
| MPC 分层参考（四足） | Convex MPC + WBC 分支 | [legbot-MPC-WBC](../entities/legbot-mpc-wbc.md) |

## 本知识链覆盖什么

| 层次 | 典型问题 | 站内入口 |
|------|----------|----------|
| 概念 | WBC 解决什么 | [Whole-Body Control](../concepts/whole-body-control.md) |
| 方法 | TSID / HQP | [TSID](../concepts/tsid.md)、[HQP](../concepts/hqp.md) |
| 安全 | CBF / CLF / 安全过滤 | [Control Barrier Function](../concepts/control-barrier-function.md)、[Safety Filter](../concepts/safety-filter.md) |
| 集成 | MPC 与 WBC | [MPC-WBC Integration](../concepts/mpc-wbc-integration.md) |
| 对比 | WBC vs 端到端 RL | [WBC vs RL](../comparisons/wbc-vs-rl.md) |

## 与其他知识链的关系

- **[Locomotion](./hub-locomotion.md)**：步态与平衡是 WBC 典型应用。
- **[WBT](./hub-wbt.md)**：跟踪策略常与 WBC/PD 层叠。
- **[安全微调](./hub-safe-fine-tuning.md)**：CBF/CLF 常作为真机 RL 安全壳。

## 关联页面

- [Whole-Body Coordination](../concepts/whole-body-coordination.md)
- [Floating-Base Dynamics](../concepts/floating-base-dynamics.md)
- [Centroidal Dynamics](../concepts/centroidal-dynamics.md)

## 核心原理：先区分接触约束和任务优先级

在浮基动力学下先满足力平衡和接触可行条件，再分配运动任务；硬层级保护高优先级任务的最优解，单层加权只是在给定权重间折中。TSID 是求解接口，不等同于任意优化器或安全认证。

## 工程实践

记录每个周期的接触集合、参考量单位、约束可行性与残差。出现不可行时，区分接触估计错误、参考冲突和求解超时；不得将一次成功跟踪当作整个可行域的保证。

## 局限

模型与摩擦估计失配、状态延迟和接触切换会破坏推断的裕量；CBF 只能在明确模型、状态估计和可行条件下提供相应保证。

## 推荐继续阅读

先读 [浮基动力学](../concepts/floating-base-dynamics.md)，再对照 [MPC 与 WBC 接口](../concepts/mpc-wbc-integration.md) 的目标和时域。

## 参考来源

- [本轮原文核对](../../sources/notes/node-health-inbound-2026-12-12-r26.md)

- 本库归纳自 [Whole-Body Control](../concepts/whole-body-control.md)、[TSID](../concepts/tsid.md)、[HQP](../concepts/hqp.md)
- 经典线 ingest：[khatib_sentis_ijhr_2004](../../sources/papers/khatib_sentis_ijhr_2004_whole_body_dynamic_behavior.md)、[sentis_khatib_icra_2006](../../sources/papers/sentis_khatib_icra_2006_whole_body_control_framework.md)、[controlit_arxiv_1506_01075](../../sources/papers/controlit_arxiv_1506_01075.md)、[legbot_mpc_wbc](../../sources/repos/legbot_mpc_wbc.md)
- 知识链定义：[docs/depth-filters.js](../../docs/depth-filters.js)（`wbc` 命中规则）
- 上游原始资料（本链概念页共同的 ingest 来源）：[Whole-Body Control / TSID / HQP 核心论文](../../sources/papers/whole_body_control.md)、[PAC-MAN：感知感知 CBF-RL 全身安全（arXiv:2607.28623）](../../sources/papers/pac_man_perceptive_cbf_rl_arxiv_2607_28623.md)、[GentleHumanoid：上肢柔顺接触交互](../../sources/papers/gentlehumanoid_upper_body_compliance.md)
