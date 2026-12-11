---
type: entity
project_id: zhaowei-zwhand-dexterous-hand
tags:
  - dexterous-hand
  - china
  - industry
  - humanoid-hardware
status: complete
updated: 2026-11-03
related:
  - ../overview/humanoid-hardware-101-linear-transmission-bearings.md
  - ../concepts/humanoid-mass-production-engineering.md
  - ../overview/humanoid-hardware-101-supply-chain-economics.md
  - ../concepts/dexterous-hand-industry-core-players.md
original:
  - ../../sources/blogs/wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md
sources:
  - ../../sources/blogs/wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md
summary: "兆威机电从微型传动系统（小模数齿轮、微型减速器、精密注塑件）向下延伸做灵巧手，ZWHAND 系列走「驱动单元放进指关节」的短传动链路线。"
---

# 兆威机电 ZWHAND 灵巧手

**兆威机电 ZWHAND 灵巧手** 属于 [Zane Hub 灵巧手行业综述](https://mp.weixin.qq.com/s/GgZdcerpXldZ0C_KvwFBoA) 的「零部件下探（微型传动）」。本页只整理文章表述；指标与价格未独立核实。

## 一句话定义

**兆威机电从微型传动系统（小模数齿轮、微型减速器、精密注塑件）向下延伸做灵巧手，ZWHAND 系列走「驱动单元放进指关节」的短传动链路线。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DoF | Degrees of Freedom | 自由度；文章强调应看「有效自由度」而非参数表自由度 |

## 为什么重要

- 在综述的行业分工里，它代表「零部件下探（微型传动）」这一类；横向对比见 [灵巧手行业核心企业与工程约束（Zane Hub 综述）](../concepts/dexterous-hand-industry-core-players.md)。

## 文章所述要点

- 文章称其底子是微型传动：消费电子、汽车电子、医疗设备领域多年的小模数齿轮、微型减速器与精密注塑，模具、齿轮、注塑、组装垂直整合。
- 2024 年 11 月发布把驱动单元放进指关节的灵巧手：17 个主动自由度、0.1 秒级响应、单指节精度误差低于 0.3 度、核心组件寿命超过 1 万小时。
- 2025 年 ZWHAND 品牌推出 LM06、DM17、DM20 三个型号，分别内置 6、17、20 个微型电机；把微型电机、减速器、力觉传感器与控制模块集成在整手结构里。
- 投资途见科技（可拉伸多模态电子皮肤），意图把「动得准」和「摸得准」绑在一起；苏州基地总投资约 12 亿元、建筑面积超 10 万平方米，具备年产数百万套微型驱动系统的能力。

## 优势与边界（作者表述）

短传动链响应快、损失小、结构紧凑，代价是手指体积难压缩、散热与维修更棘手；触觉依赖合作。文章称这与特斯拉把执行器移到前臂的长传动链是相反的工程取舍。

## 核对

- 未访问企业官网或其他来源，文中数字均为作者表述，未核实。

## 核心原理与机制：机制与架构图

```mermaid
flowchart LR
    Base["兆威机电微型传动底座 (小模数齿轮 / 微型减速器 / 精密注塑)"] --> Route["ZWHAND 短传动链路线 (驱动单元放进指关节: LM06 / DM17 / DM20)"]
    Tujian["途见科技投资合作 (可拉伸多模态电子皮肤)"] -->|"补足触觉感知"| Hand["整手集成 (微型电机 + 减速器 + 力觉传感器 + 控制模块)"]
    Route --> Hand
    Hand --> Tradeoff["工程取舍: 响应快/损失小/紧凑 vs 手指体积/散热/维修挑战"]
```

## 工程实践

- **部署与复用边界：** 该节点当前无可独立执行的官方源码入口；工程对照应结合原文公开协议、评测条件与关联组件核验。

### 源码运行时序图

**不适用**：硬件产品或商业传感系统，公开资料中未提供开源控制固件、SDK 或可运行算法仓库。

## 局限与风险

- **局限与风险：** 本条目基于当前可公开访问的一手资料与策展归档编译，具体参数、接口开放度与长期维护状态仍以官方后续发布为准。

## 关联页面

- [humanoid-hardware-101-linear-transmission-bearings](../overview/humanoid-hardware-101-linear-transmission-bearings.md)
- [humanoid-mass-production-engineering](../concepts/humanoid-mass-production-engineering.md)
- [humanoid-hardware-101-supply-chain-economics](../overview/humanoid-hardware-101-supply-chain-economics.md)
- [dexterous-hand-industry-core-players](../concepts/dexterous-hand-industry-core-players.md)

- [机器人操作](../tasks/manipulation.md)：了解物体抓取与操作任务。
- [机器人操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：了解机械臂、末端与控制接口。

## 参考来源

- [wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md](../../sources/blogs/wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md)
- [原文（微信公众号）](https://mp.weixin.qq.com/s/GgZdcerpXldZ0C_KvwFBoA)

## 推荐继续阅读

- <https://mp.weixin.qq.com/s/GgZdcerpXldZ0C_KvwFBoA>
