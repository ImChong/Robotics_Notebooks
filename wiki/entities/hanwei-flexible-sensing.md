---
type: entity
project_id: hanwei-flexible-sensing
tags:
  - dexterous-hand
  - china
  - industry
  - humanoid-hardware
status: complete
updated: 2026-12-12
related:
  - ../concepts/tactile-sensing.md
  - ../overview/humanoid-hardware-101-sensing-end-effectors.md
  - ../concepts/dexterous-hand-industry-core-players.md
original:
  - ../../sources/repos/rank500-20261212-604.md
sources:
  - ../../sources/repos/rank500-20261212-604.md
  - ../../sources/blogs/wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md
summary: "汉威科技在文中被描述为在柔性传感与气体传感上有长期积累的企业（文章仅一句话）。"
---

# 汉威科技 柔性传感

**汉威科技 柔性传感** 属于 [Zane Hub 灵巧手行业综述](https://mp.weixin.qq.com/s/GgZdcerpXldZ0C_KvwFBoA) 的「感知专精（触觉器件）」。本页只整理文章表述；指标与价格未独立核实。

## 一句话定义

**汉威科技在文中被描述为在柔性传感与气体传感上有长期积累的企业（文章仅一句话）。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DoF | Degrees of Freedom | 自由度；文章强调应看「有效自由度」而非参数表自由度 |

## 为什么重要

- 在综述的行业分工里，它代表「感知专精（触觉器件）」这一类；横向对比见 [灵巧手行业核心企业与工程约束（Zane Hub 综述）](../concepts/dexterous-hand-industry-core-players.md)。

## 文章所述要点

- 文章只在「感知专精派」中以一句话提及：柔性传感与气体传感的长期积累。

## 机制与架构图

```mermaid
flowchart LR
    Role["灵巧手行业分工: 感知专精 (触觉器件)"] --> Hanwei["汉威科技 (柔性传感与气体传感积累)"]
    Hanwei --> Sensor["触觉传感元件方向"]
    Sensor -.->|"指标与价格未独立核实"| Hand["灵巧手与人形末端感知集成"]
```

## 优势与边界（作者表述）

文章没有给出具体指标；本节点只有这一句话，其余信息未核实。

## 核对

- 未访问企业官网或其他来源，文中数字均为作者表述，未核实。

## 核心机制

汉威科技在文中被描述为在柔性传感与气体传感上有长期积累的企业（文章仅一句话）。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

官方公告不提供整机误差、长期漂移和最终采购价，不能代替具体产品规格和实测。

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [tactile-sensing](../concepts/tactile-sensing.md)
- [humanoid-hardware-101-sensing-end-effectors](../overview/humanoid-hardware-101-sensing-end-effectors.md)
- [dexterous-hand-industry-core-players](../concepts/dexterous-hand-industry-core-players.md)
- [Robot Sensor Interface and Integration · 机器人传感器接口与集成](../methods/robot-sensor-integration.md)：柔性触觉传感器件是灵巧手与人形末端执行器获取接触反馈的重要感知硬件基础。
- [Manipulation](../tasks/manipulation.md)：触觉感知元件支撑灵巧手在物体抓取与接触交互操作中的精细力与接触感知。

## 参考来源

- [固定版本原文核对](../../sources/repos/rank500-20261212-604.md)

- [wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md](../../sources/blogs/wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md)
- [原文（微信公众号）](https://mp.weixin.qq.com/s/GgZdcerpXldZ0C_KvwFBoA)

## 推荐继续阅读

- [tactile-sensing](../concepts/tactile-sensing.md)
- [humanoid-hardware-101-sensing-end-effectors](../overview/humanoid-hardware-101-sensing-end-effectors.md)
