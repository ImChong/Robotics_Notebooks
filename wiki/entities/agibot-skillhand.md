---
type: entity
project_id: agibot-skillhand
project: https://www.agibot.com.cn/news/company/post-33
tags:
  - dexterous-hand
  - china
  - industry
  - humanoid-hardware
status: complete
updated: 2026-12-22
related:
  - ../entities/humanoid-robot.md
  - ../entities/agibot-world-2026.md
  - ../concepts/dexterous-hand-industry-core-players.md
original:
  - ../../sources/sites/agibot-visual-tactile-hand-2024.md
sources:
  - ../../sources/sites/agibot-visual-tactile-hand-2024.md
  - ../../sources/blogs/wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md
summary: "智元 19 自由度视触觉手中有 12 个主动自由度。厂商分别列出整手抓握 5 kg 和自锁提拉 30 kg，二者的受力条件不同。"
---

# 智元 SkillHand

## 一句话定义

智元 2024 年公开的五指手通过主动对掌、触觉反馈和力位混合控制完成抓握，厂商分别给出**整手抓握 5 kg** 和**自锁提拉 30 kg**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DoF | Degree of Freedom | 自由度，区分机构自由度与主动自由度 |
| MEMS | Microelectromechanical Systems | 微机电系统，用于感知接触 |
| SDK | Software Development Kit | 软件开发工具包，须逐型号确认 |

## 为什么重要

搬运时需要靠手指维持抓握。自锁提拉时，手与负载之间的约束已改变。用 30 kg 为自由抓握任务选型会高估能力。横向比较见[灵巧手行业核心企业与工程约束](../concepts/dexterous-hand-industry-core-players.md)。

## 核心机制

四根模块化手指配合可主动对掌的拇指，19 个自由度中 12 个主动。厂商披露了反馈类型和控制方式，未说明逐指传感器布局。

```mermaid
flowchart LR
  V["视觉观测"] --> C["力位混合控制"]
  C --> H["四指与对掌拇指"]
  H --> O["与物体接触"]
  O --> S["MEMS 触觉与视触觉"]
  S -->|"压力、形状和纹理信息"| C
```

## 源码运行时序图

不适用。2024-09-20 厂商说明未提供这款五指手的运行入口。文中提供 SDK 的产品是另一款夹爪 OmniPicker。

## 工程实践

先按任务区分主动抓握和自锁提拉，再记录物体形状、接触面、姿态、持续时间与滑移量。比较手指独立控制能力时使用主动自由度，不能从 19 推算驱动通道数。

## 局限与风险

- 页面沿用行业综述的 SkillHand 名称。厂商原文称“视触觉五指灵巧手”，下述资料只能确认该次发布的配置，不能据此确定所有同名产品的代际。
- 厂商没有披露负载测试协议。综述中的螺丝刀、倒水、麻将等举例未给出可比的成功率。

## 关联页面

- [humanoid-robot](../entities/humanoid-robot.md)
- [agibot-world-2026](../entities/agibot-world-2026.md)
- [dexterous-hand-industry-core-players](../concepts/dexterous-hand-industry-core-players.md)
- [Manipulation](../tasks/manipulation.md)：比较不同抓型对应的任务成功条件。
- [Robotic Manipulation Systems · 机器人操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：代表本体自研的灵巧末端执行器路线，将视觉与触觉传感集成至操作系统中。

## 参考来源

- [智元 2024 年产品技术说明归档](../../sources/sites/agibot-visual-tactile-hand-2024.md)（[原文第 1 节](https://www.agibot.com.cn/news/company/post-33)）
- [wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md](../../sources/blogs/wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md)
- [原文（微信公众号）](https://mp.weixin.qq.com/s/GgZdcerpXldZ0C_KvwFBoA)

## 推荐继续阅读

- [humanoid-robot](../entities/humanoid-robot.md)
- [agibot-world-2026](../entities/agibot-world-2026.md)
