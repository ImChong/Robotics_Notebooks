---
type: entity
project_id: agibot-skillhand
tags:
  - dexterous-hand
  - china
  - industry
  - humanoid-hardware
status: complete
updated: 2026-11-03
related:
  - ../entities/humanoid-robot.md
  - ../entities/agibot-world-2026.md
  - ../concepts/dexterous-hand-industry-core-players.md
sources:
  - ../../sources/blogs/wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md
summary: "智元的 SkillHand 有 19 个自由度（12 个主动）、最大负载 30 kg，集成视觉与触觉，用真实任务（螺丝刀、倒水、打麻将等）迭代手的设计。"
---

# 智元 SkillHand

**智元 SkillHand** 属于 [Zane Hub 灵巧手行业综述](https://mp.weixin.qq.com/s/GgZdcerpXldZ0C_KvwFBoA) 的「本体自研」。本页只整理文章表述；指标与价格未独立核实。

## 一句话定义

**智元的 SkillHand 有 19 个自由度（12 个主动）、最大负载 30 kg，集成视觉与触觉，用真实任务（螺丝刀、倒水、打麻将等）迭代手的设计。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DoF | Degrees of Freedom | 自由度；文章强调应看「有效自由度」而非参数表自由度 |

## 为什么重要

- 在综述的行业分工里，它代表「本体自研」这一类；横向对比见 [灵巧手行业核心企业与工程约束（Zane Hub 综述）](../concepts/dexterous-hand-industry-core-players.md)。

## 文章所述要点

- 文章称其 19 自由度（12 主动）、最大负载 30 kg，集成视觉与触觉，能完成使用螺丝刀、倒水、打麻将等动作。
- 文章归纳的优势是场景数据与整机验证：手在真实任务里迭代，比在实验室堆参数更有效。

## 机制与架构图

```mermaid
flowchart LR
  Spec["灵巧手硬件配置（19 自由度 / 12 主动，最大负载 30 kg）"] --> Sensor["集成视觉与触觉传感"]
  Sensor --> Tasks["真实任务验证（使用螺丝刀、倒水、打麻将等）"]
  Tasks -->|"场景数据与整机反馈"| Iter["迭代 SkillHand 机械与传感器设计"]
  Iter --> Spec
  Iter --> Role["行业定位（本体自研：以自用为主，外供有限）"]
```

## 优势与边界（作者表述）

以自用为主，外供有限。

## 核对

- 未访问企业官网或其他来源，文中数字均为作者表述，未核实。

## 核心机制

智元的 SkillHand 有 19 个自由度（12 个主动）、最大负载 30 kg，集成视觉与触觉，用真实任务（螺丝刀、倒水、打麻将等）迭代手的设计。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [humanoid-robot](../entities/humanoid-robot.md)
- [agibot-world-2026](../entities/agibot-world-2026.md)
- [dexterous-hand-industry-core-players](../concepts/dexterous-hand-industry-core-players.md)
- [Manipulation](../tasks/manipulation.md)：通过拧螺丝、倒水、打麻将等真实精细操作任务验证并迭代灵巧手硬件与传感设计。
- [Robotic Manipulation Systems · 机器人操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：代表本体自研的灵巧末端执行器路线，将视觉与触觉传感集成至操作系统中。

## 参考来源

- [wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md](../../sources/blogs/wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md)
- [原文（微信公众号）](https://mp.weixin.qq.com/s/GgZdcerpXldZ0C_KvwFBoA)

## 推荐继续阅读

- [humanoid-robot](../entities/humanoid-robot.md)
- [agibot-world-2026](../entities/agibot-world-2026.md)
