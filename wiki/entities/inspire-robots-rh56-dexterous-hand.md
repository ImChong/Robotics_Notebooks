---
type: entity
project_id: inspire-robots-rh56-dexterous-hand
tags:
  - dexterous-hand
  - china
  - industry
  - humanoid-hardware
status: complete
updated: 2026-12-12
related:
  - ../concepts/dexterous-hand-payload-core-metrics.md
  - ../concepts/dexterous-kinematics.md
  - ../concepts/dexterous-hand-industry-core-players.md
sources:
  - ../../sources/sites/last500-20261212-0056-inspire-robots-rh56-dexterous-hand.md
  - ../../sources/blogs/wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md
summary: "因时机器人（成立于 2016 年）把微型伺服电缸做成标准化产品，RH56 系列灵巧手是多根微型电缸加机构件的组合，主打「够用、可靠、买得到」。"
original: ../../sources/sites/last500-20261212-0056-inspire-robots-rh56-dexterous-hand.md
---

# 因时机器人 RH56 灵巧手

**因时机器人 RH56 灵巧手** 属于 [Zane Hub 灵巧手行业综述](https://mp.weixin.qq.com/s/GgZdcerpXldZ0C_KvwFBoA) 的「零部件下探（伺服电缸）」。本页只整理文章表述；指标与价格未独立核实。

## 一句话定义

**因时机器人（成立于 2016 年）把微型伺服电缸做成标准化产品，RH56 系列灵巧手是多根微型电缸加机构件的组合，主打「够用、可靠、买得到」。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DoF | Degrees of Freedom | 自由度；文章强调应看「有效自由度」而非参数表自由度 |

## 为什么重要

- 在综述的行业分工里，它代表「零部件下探（伺服电缸）」这一类；横向对比见 [灵巧手行业核心企业与工程约束（Zane Hub 综述）](../concepts/dexterous-hand-industry-core-players.md)。

## 文章所述要点

- RH56 系列：6 个自由度、12 个关节，指尖输出力约 3 kg；FTP 系列增加触觉感知。
- 模块化：电缸行程、推力、编码器、控制接口有标准可循，整手开发不必从电机绕线开始，成本也更易控制。
- 文章称其是国内最早把灵巧手价格做到万元级的企业之一，公开报道中单手价格约 5 万元级（此处原文数字表述有出入，见核对）。

## 机制与架构图

```mermaid
flowchart LR
    Actuator["标准化微型伺服电缸 (行程 / 推力 / 编码器 / 控制接口)"] --> Hand["因时 RH56 灵巧手 (6 自由度 / 12 关节 / 指尖约 3 kg)"]
    Mech["机构件"] --> Hand
    Tactile["FTP 系列扩展触觉感知"] -.-> Hand
    Hand --> Action["抓、握、捏等基础动作"]
    Action --> Scene["工业分拣 / 科研教学 / 服务机器人"]
```

## 优势与边界（作者表述）

6 个自由度能完成抓、握、捏等基础动作，但手内旋转、精细捏取、工具使用等无法与高自由度方案相比；更适合工业分拣、科研教学、服务机器人。

## 核对

- 原文先说「万元级」又说「公开报道中单手价格约 5 万元级」，口径不一致，本页不判断实际价格。

## 核心机制

因时机器人（成立于 2016 年）把微型伺服电缸做成标准化产品，RH56 系列灵巧手是多根微型电缸加机构件的组合，主打「够用、可靠、买得到」。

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
- [dexterous-kinematics](../concepts/dexterous-kinematics.md)
- [dexterous-hand-industry-core-players](../concepts/dexterous-hand-industry-core-players.md)

- [机器人操作](../tasks/manipulation.md)：了解物体抓取与操作任务。
- [机器人操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：了解机械臂、末端与控制接口。

## 参考来源

- [一手原文核对](../../sources/sites/last500-20261212-0056-inspire-robots-rh56-dexterous-hand.md)：产品规格区分 12 个物理关节与 6 个自由度；表中 DF/BF 标注的抓力不同，不能把同系列任一参数套到所有型号。

- [wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md](../../sources/blogs/wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md)
- [原文（微信公众号）](https://mp.weixin.qq.com/s/GgZdcerpXldZ0C_KvwFBoA)

## 推荐继续阅读

- [dexterous-hand-payload-core-metrics](../concepts/dexterous-hand-payload-core-metrics.md)
- [dexterous-kinematics](../concepts/dexterous-kinematics.md)
