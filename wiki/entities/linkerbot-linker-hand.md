---
type: entity
project_id: linkerbot-linker-hand
tags:
  - dexterous-hand
  - china
  - industry
  - humanoid-hardware
status: complete
updated: 2026-12-12
related:
  - ../concepts/dexterous-kinematics.md
  - ../entities/cn-os-linkerhand-python-sdk.md
  - ../entities/cn-os-linkerhand-urdf.md
  - ../concepts/dexterous-hand-industry-core-players.md
sources:
  - ../../sources/sites/last500-20261212-0065-linkerbot-linker-hand.md
  - ../../sources/blogs/wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md
summary: "灵心巧手的 Linker Hand 系列覆盖 11 到 42 个自由度，用「自由度矩阵」覆盖长尾需求，并推开源灵巧手换取开发者与场景数据。"
original: ../../sources/sites/last500-20261212-0065-linkerbot-linker-hand.md
---

# 灵心巧手 Linker Hand

**灵心巧手 Linker Hand** 属于 [Zane Hub 灵巧手行业综述](https://mp.weixin.qq.com/s/GgZdcerpXldZ0C_KvwFBoA) 的「灵巧手专营」。本页只整理文章表述；指标与价格未独立核实。

## 一句话定义

**灵心巧手的 Linker Hand 系列覆盖 11 到 42 个自由度，用「自由度矩阵」覆盖长尾需求，并推开源灵巧手换取开发者与场景数据。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DoF | Degrees of Freedom | 自由度；文章强调应看「有效自由度」而非参数表自由度 |

## 为什么重要

- 在综述的行业分工里，它代表「灵巧手专营」这一类；横向对比见 [灵巧手行业核心企业与工程约束（Zane Hub 综述）](../concepts/dexterous-hand-industry-core-players.md)。

## 文章所述要点

- Linker Hand 系列 11–42 自由度：工业版 25–30、科研版最高 42，单指最高 9 个自由度、360 度旋转。
- T10 与 T20 售价分别为 19999 元与 49999 元，把高自由度灵巧手拉到消费级价格区间。
- 2026 年的 L20 Lite 采用蜗轮蜗杆与连杆混合传动、10 个主动自由度，强调高自由度、高性能与可负担价格。
- 文章称其还推开源灵巧手，试图用开源生态换开发者与场景数据。库内已有其 SDK / URDF 相关仓库节点（cn-os-linkerhand-*）。

## 机制与架构图

```mermaid
flowchart TD
    Matrix["Linker Hand 自由度矩阵 (11-42 DoF)"] --> Ind["工业版 (25-30 DoF)"]
    Matrix --> Res["科研版 (最高 42 DoF / 单指 9 DoF)"]
    Matrix --> Lite["L20 Lite (蜗轮蜗杆与连杆混合传动 / 10 主动 DoF)"]
    Matrix --> Consumer["T10 / T20 消费级价格区间"]
    Open["开源生态 (开源灵巧手 / Python SDK / URDF)"] --> Dev["开发者社区与应用场景"]
    Ind & Res & Lite & Consumer --> Dev
    Dev -->|"场景数据与反馈"| Matrix
```

## 优势与边界（作者表述）

优势是覆盖广、迭代快、价格激进；风险是 42 自由度科研版只能展示上限，工业客户关心的 25–30 自由度版本的寿命、良率与售后仍待验证。

## 核对

- 未访问企业官网或其他来源，文中数字均为作者表述，未核实。

## 核心机制

灵心巧手的 Linker Hand 系列覆盖 11 到 42 个自由度，用「自由度矩阵」覆盖长尾需求，并推开源灵巧手换取开发者与场景数据。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [dexterous-kinematics](../concepts/dexterous-kinematics.md)
- [cn-os-linkerhand-python-sdk](../entities/cn-os-linkerhand-python-sdk.md)
- [cn-os-linkerhand-urdf](../entities/cn-os-linkerhand-urdf.md)
- [dexterous-hand-industry-core-players](../concepts/dexterous-hand-industry-core-players.md)

- [机器人操作](../tasks/manipulation.md)：了解物体抓取与操作任务。
- [机器人操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：了解机械臂、末端与控制接口。

## 参考来源

- [一手原文核对](../../sources/sites/last500-20261212-0065-linkerbot-linker-hand.md)：L20 规格将 16 主动自由度与 5 被动自由度区分；21 处关节与 21 个驱动轴不是同一说法，比较不同手型要按主动维度。

- [wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md](../../sources/blogs/wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md)
- [原文（微信公众号）](https://mp.weixin.qq.com/s/GgZdcerpXldZ0C_KvwFBoA)

## 推荐继续阅读

- [dexterous-kinematics](../concepts/dexterous-kinematics.md)
- [cn-os-linkerhand-python-sdk](../entities/cn-os-linkerhand-python-sdk.md)
