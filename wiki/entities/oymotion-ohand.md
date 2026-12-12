---
type: entity
project_id: oymotion-ohand
tags:
  - dexterous-hand
  - china
  - industry
  - humanoid-hardware
status: complete
updated: 2026-12-12
related:
  - ../concepts/dexterous-hand-payload-core-metrics.md
  - ../entities/cn-os-rohand-gen2-urdf-ros2.md
  - ../entities/cn-os-rohand-ros2-pkg.md
  - ../concepts/dexterous-hand-industry-core-players.md
sources:
  - ../../sources/sites/last500-20261212-0080-oymotion-ohand.md
  - ../../sources/blogs/wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md
summary: "傲意科技从假肢与康复场景切入灵巧手，OHand 系列整手负载 30 kg、单指负载 10 kg，运动控制响应快。"
original: ../../sources/sites/last500-20261212-0080-oymotion-ohand.md
---

# 傲意科技 OHand 系列

**傲意科技 OHand 系列** 属于 [Zane Hub 灵巧手行业综述](https://mp.weixin.qq.com/s/GgZdcerpXldZ0C_KvwFBoA) 的「假肢背景」。本页只整理文章表述；指标与价格未独立核实。

## 一句话定义

**傲意科技从假肢与康复场景切入灵巧手，OHand 系列整手负载 30 kg、单指负载 10 kg，运动控制响应快。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DoF | Degrees of Freedom | 自由度；文章强调应看「有效自由度」而非参数表自由度 |

## 为什么重要

- 在综述的行业分工里，它代表「假肢背景」这一类；横向对比见 [灵巧手行业核心企业与工程约束（Zane Hub 综述）](../concepts/dexterous-hand-industry-core-players.md)。

## 文章所述要点

- 文章称假肢场景对重量、噪音、续航与安全性要求极高，这些工程经验平移到人形机器人是其差异化。
- 整手负载 30 kg、单指负载 10 kg；产品形态更偏「有力、可靠」而非「灵巧、通用」。
- 库内已有 ROHand / OYMotion 相关仓库节点（cn-os-rohand-*）。

## 机制与架构图

```mermaid
flowchart LR
    Exp["假肢与康复场景经验 (重量 / 噪音 / 续航 / 安全性)"] --> OHand["傲意科技 OHand 系列 (整手负载 30kg / 单指 10kg / 快速响应)"]
    OHand --> Repo["配套软件与描述文件 (ROHand URDF / ROS 2 功能包)"]
    Repo --> Robot["人形机器人高负载抓取集成"]
```

## 优势与边界（作者表述）

精细操作与自由度偏弱。

## 核对

- 「傲意科技」与 OHand、ROHand 仓库的对应关系按文章与库内已有节点命名推定，未访问官网核实。

## 核心机制

傲意科技从假肢与康复场景切入灵巧手，OHand 系列整手负载 30 kg、单指负载 10 kg，运动控制响应快。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [dexterous-hand-payload-core-metrics](../concepts/dexterous-hand-payload-core-metrics.md)
- [cn-os-rohand-gen2-urdf-ros2](../entities/cn-os-rohand-gen2-urdf-ros2.md)
- [cn-os-rohand-ros2-pkg](../entities/cn-os-rohand-ros2-pkg.md)
- [dexterous-hand-industry-core-players](../concepts/dexterous-hand-industry-core-players.md)

- [机器人操作](../tasks/manipulation.md)：了解物体抓取与操作任务。
- [机器人操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：了解机械臂、末端与控制接口。

## 参考来源

- [一手原文核对](../../sources/sites/last500-20261212-0080-oymotion-ohand.md)：OHand 官方页面归类为面向上肢使用的肌电假肢产品，手部模式/产品系列用途与工业机械臂版本的 ROHand 不等同。

- [wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md](../../sources/blogs/wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md)
- [原文（微信公众号）](https://mp.weixin.qq.com/s/GgZdcerpXldZ0C_KvwFBoA)

## 推荐继续阅读

- [dexterous-hand-payload-core-metrics](../concepts/dexterous-hand-payload-core-metrics.md)
- [cn-os-rohand-gen2-urdf-ros2](../entities/cn-os-rohand-gen2-urdf-ros2.md)
