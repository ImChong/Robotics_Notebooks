---
type: overview
tags: [hub, hub-sim2real, deployment, domain-randomization, transfer]
status: complete
updated: 2026-10-22
summary: "Sim2Real 知识链汇总：图谱知识链锚点；详细知识见 concepts/sim2real，本页仅作知识链导航。"
original:
  - ../../sources/repos/awesome-sim2real.md
  - ../../sources/papers/sim2real.md
sources:
  - ../../sources/repos/awesome-sim2real.md
  - ../../sources/papers/sim2real.md
---

# Sim2Real（知识链汇总）

> **主内容页**：[Sim2Real（概念总览）](../concepts/sim2real.md) — 方法、工程流程与交叉引用以该页为准；本页仅服务图谱知识链筛选锚点。
>
> **知识链汇总**：本页是相关概念/方法的统一入口；对应策展纵深见图谱 [路线视图](../../docs/graph.html?depth=sim2real) 与 [路线页](../../roadmap/depth-sim2real.md)。

## 一句话定义

**Sim2Real（Simulation to Real）** 研究如何把 **仿真里训练好的策略** 稳定迁移到真实机器人，弥合动力学、感知、延迟与接触上的分布差距。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真到真机迁移 |
| DR | Domain Randomization | 随机化仿真参数扩宽训练分布 |
| SysID | System Identification | 辨识真机/仿真参数 |
| RMA | Rapid Motor Adaptation | 在线适应电机/动力学差异 |
| HIL | Hardware-in-the-Loop | 真实硬件 + 仿真植物闭环验证 |
| PITL | Processor-in-the-Loop | 控制环硬件在环仿真 |

## 为什么重要

- **机器人学习默认在仿真里做**：真机采样贵且危险。
- **「能跑仿真 ≠ 能跑真机」**：差距常出现在执行器、接触与感知延迟。
- **与 WBT / Locomotion 全栈相关**：高动态技能对 Sim2Real 更敏感。

## 本知识链覆盖什么

| 层次 | 典型问题 | 站内入口 |
|------|----------|----------|
| 概念 | Sim2Real 总览 | [Sim2Real](../concepts/sim2real.md) |
| 方法 | 域随机化 | [Domain Randomization](../concepts/domain-randomization.md) |
| 对比 | 迁移路线选型 | [Sim2Real Approaches](../comparisons/sim2real-approaches.md) |
| 对比 | 四条路线（可辨识性轴） | [Sim2Real Four Routes](../comparisons/sim2real-four-routes-identifiability.md) |
| 文献索引 | FreeDof 44 篇参考文献 | [Sim2Real 44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) |
| 对比 | 残差 vs Real2Sim vs 真机 RL | [Sim2Real vs Real2Sim Fine-Tuning](../comparisons/sim2real-vs-real2sim-fine-tuning.md) |
| 工程 | 部署清单 | [Sim2Real Checklist](../queries/sim2real-checklist.md)（含快速部署检查） |
| 工程 | 闭环误差分层 | [Sim2Real 闭环误差分层工程](../queries/sim2real-closed-loop-engineering.md) |
| 工程 | 单关节 SysID 实验 | [关节动力学辨识实验设计](../methods/sim2real-joint-sysid-experiment-design.md) |
| 工程 | 硬件在环 | [Hardware-in-the-Loop](../concepts/hardware-in-the-loop.md) |
| 工程 | 处理器在环 | [Processor-in-the-Loop Sim2Real](../concepts/processor-in-the-loop-sim2real.md) |
| 文献索引 | RL Sim2Real（MDP 四要素 + 综述 2502.13187） | [AwesomeSim2Real](../entities/awesome-sim2real.md)（LongchaoDa） |
| 文献索引 | Sim2Real / Real2Sim / R2S2R 闭环策展 | [Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md)（sun254667；2024–2026） |

## 核心原理：架构与路线图

```mermaid
flowchart LR
    Sim["仿真策略训练 (动力学 / 感知 / 延迟 / 接触建模)"]
    R1["SysID 系统辨识"]
    R2["DR 域随机化"]
    R3["在线适应 (如 RMA / 特权训练)"]
    R4["残差与 Real2Sim2Real 闭环"]
    Ver["在环验证 (HIL / PITL / 闭环误差分层)"]
    Real["真机部署与在线安全微调"]

    Sim --> R1
    Sim --> R2
    Sim --> R3
    Sim --> R4
    R1 --> Ver
    R2 --> Ver
    R3 --> Ver
    R4 --> Ver
    Ver --> Real
```

## 与其他知识链的关系

- **[安全微调](./hub-safe-fine-tuning.md)**：Sim2Real 链路的最后一段在线适配。
- **[IL/RL](./hub-learning.md)**：训练范式与迁移策略 jointly 设计。
- **[通信协议](./hub-communication.md)**：真机延迟与仿真假设对齐。

## 工程实践与复用建议

- **使用与检索入口：** 对照本页核心机制与关联实体节点，在实际工程与实验复现中按对应具体项目与源码入口核对参数与接口边界。

## 局限与风险

- **适用边界：** 本页归纳受限于所引用原始论文、文档或开源仓库在入库时点披露的实验范围与实现公开度，跨任务/跨平台外推需补充独立验证。

## 关联页面

- [StairMaster](../entities/paper-stairmaster.md) — 四足攀爬镂空楼梯，噪声深度下的 sim-to-real 零样本部署
- [System Identification](../concepts/system-identification.md)
- [关节动力学辨识实验设计](../methods/sim2real-joint-sysid-experiment-design.md)
- [Privileged Training](../concepts/privileged-training.md)
- [Data Flywheel](../concepts/data-flywheel.md)
- [Sim2Real 闭环误差分层工程](../queries/sim2real-closed-loop-engineering.md)
- [AwesomeSim2Real（LongchaoDa）](../entities/awesome-sim2real.md) — RL Sim2Real MDP taxonomy + [2502.13187 综述](../entities/paper-survey-sim2real-rl-foundation-models.md)
- [Awesome-Real2Sim2Real（精选集）](../entities/awesome-real2sim2real.md) — Sim2Real / Real2Sim / Real2Sim2Real 闭环文献索引

## 参考来源

- 本库归纳自 [Sim2Real](../concepts/sim2real.md) 及 comparisons/queries 迁移系列页
- [自由度FreeDof：四条路线梳理](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md) — SysID / DR / 适应 / 残差可辨识性对比
- [自由度FreeDof：Sim2Real 动力学辨识](../../sources/blogs/wechat_freedof_sim2real_dynamics_identification.md) — 单关节 SysID 实验入口（姊妹篇）
- [深蓝具身智能公众号文归档](../../sources/blogs/wechat_shenlan_sim2real_sysid_to_adaptation.md) — 闭环叙事入口
- **ingest 档案：** [sources/repos/awesome-sim2real.md](../../sources/repos/awesome-sim2real.md) — AwesomeSim2Real（LongchaoDa）+ 2502.13187 综述
- **ingest 档案：** [sources/repos/awesome-real2sim2real.md](../../sources/repos/awesome-real2sim2real.md) — Awesome-Real2Sim2Real 迁移闭环策展清单
- 知识链定义：[docs/depth-filters.js](../../docs/depth-filters.js)（`sim2real` 命中规则）

## 推荐继续阅读

- 参照「参考来源」与「关联页面」继续延伸阅读。
