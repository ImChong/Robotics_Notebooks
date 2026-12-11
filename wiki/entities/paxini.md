---
type: entity
tags: [data-collection, tactile, wearable, humanoid, china, paxini]
status: complete
updated: 2026-11-15
summary: "帕西尼 Paxini：触觉传感器–灵巧手–人形矩阵 + 万㎡级全模态实景采集工厂（津/汉等）；PXCap 手套采集视触关节数据；与京东云等共建数据商城。"
related:
  - ./mimic-wearable-u1.md
  - ../queries/humanoid-robot-data-collection-landscape.md
  - ../tasks/manipulation.md
  - ../concepts/dexterous-hand-industry-core-players.md
sources:
  - ../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md
  - ../../sources/blogs/wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md
original: ../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md
---

# Paxini（帕西尼感知科技）

**Paxini**（帕西尼感知科技，深圳）以 **高精度触觉传感** 为核心，构建「传感器–灵巧手–人形」产品矩阵，并运营 **Human-Centered 全模态实景数据采集工厂**（天津、武汉等），用 **PXCap** 系列触觉手套在真人操作中产出海量视–触–关节对齐数据，供具身基础模型训练。

## 一句话定义

**用自营万㎡实景工厂 + 触觉采集手套，把人类手上的力、形、轨迹变成可售卖的具身训练数据。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VTLA | Vision-Tactile-Language-Action | Paxini 自研具身模型族（如 OmniVTLA） |
| DoF | Degrees of Freedom | 手套/手的高维运动与触觉通道 |
| IL | Imitation Learning | 采集数据的主要下游用途 |
| EID | Embodied Intelligence Data | 具身智能数据（工厂命名） |
| JD | JD.com | 与京东云等合作数据商城分发 |

## 为什么重要

- **地产即数据基础设施：** Substack 转述其津/汉等地 **合计约 10 万㎡** 实景基地，把房地产当采集车间——与 [Brookfield](./brookfield-physical-ai-data.md) 等地产数据叙事同构。
- **采集–执行同构：** PXCap III 强调手套与末端执行器几何/传感对齐，降低 embodiment gap。
- **与 Mimic 对照：** [mimic wearable U1](./mimic-wearable-u1.md) 面向瑞士工厂外骨骼；Paxini 面向中国工业+生活场景规模化工厂。

## 核心信息

| 项 | 内容 |
|----|------|
| **总部** | 深圳（2021 成立） |
| **硬件** | PXCap / PXDex 触觉采集手套与末端；TORA 等人形平台 |
| **工厂** | 天津超级工厂 + 武汉/宿迁/自贡/赣州等；公开报道 **年产出亿级** 数据点 |
| **商业** | 与京东云、腾讯云、百度云等合作 **具身数据商城** |
| **开源** | 硬件/数据 **商业授权**；非开源科研栈 |

## 机制与架构图

```mermaid
flowchart LR
    A["实景采集工厂 (天津/武汉等)"] --> B["PXCap / PXDex 触觉手套与末端"]
    B --> C["真人操作全模态数据 (视-触-关节对齐)"]
    C --> D["具身基础模型训练 (OmniVTLA / IL)"]
    C --> E["具身数据商城分发 (京东云/腾讯云/百度云)"]
```

## 核心机制

帕西尼 Paxini：触觉传感器–灵巧手–人形矩阵 + 万㎡级全模态实景采集工厂（津/汉等）；PXCap 手套采集视触关节数据；与京东云等共建数据商城。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

### 源码运行时序图

**不适用**：硬件产品或商业传感系统，公开资料中未提供开源控制固件、SDK 或可运行算法仓库。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [人形数据采集产业地图](../queries/humanoid-robot-data-collection-landscape.md)
- [mimic wearable U1](./mimic-wearable-u1.md)

- [机器人操作](../tasks/manipulation.md)：了解物体抓取与操作任务。
- [机器人操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：了解机械臂、末端与控制接口。

## 参考来源

- [LeoInAI Substack 摘录](../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md)

## 推荐继续阅读

- Paxini 官方新闻与 PXCap III 发布材料（公开报道）
