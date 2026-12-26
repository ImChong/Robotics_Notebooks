---
type: overview
tags: [humanoid, hardware, bom, supply-chain, china, usa, category-hub]
status: complete
updated: 2026-12-26
summary: "Humanoid Hardware 101 · 07 产业与成本地缘 — 执行器难 10× 降本；传感器 3–5× 路径；中国靠 EV/无人机/消费电子供应链+产业密度，美国资本偏软件等待操作智能成熟。"
related:
  - ./humanoid-hardware-101-technology-map.md
  - ./humanoid-hardware-101-integrated-actuators.md
  - ./humanoid-hardware-101-sensing-end-effectors.md
  - ../queries/humanoid-hardware-selection.md
  - ../entities/open-source-humanoid-hardware.md
  - ../concepts/humanoid-mass-production-engineering.md
  - ../concepts/embodied-ai-commercial-moat-engineering-metrics.md
original:
  - ../../sources/raw/wechat_humanoid_hardware_101_2026-06-01.md
sources:
  - ../../sources/blogs/wechat_human_five_humanoid_hardware_101.md
  - ../../sources/raw/wechat_humanoid_hardware_101_2026-06-01.md
  - ../../sources/blogs/wechat_zanehub_humanoid_mass_production_experience.md
---

# Humanoid Hardware 101 · 07：产业与成本地缘

> **分类页**：**人形机器人产业格局、成本分析、地缘格局、潜在领先者** 及文末观察。

## 一句话定义

**Humanoid Hardware 101 · 07：产业与成本地缘**：Humanoid Hardware 101 · 07 产业与成本地缘 — 执行器难 10× 降本；传感器 3–5× 路径；中国靠 EV/无人机/消费电子供应链+产业密度，美国资本偏软件等待操作智能成熟。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BOM | Bill of Materials | 物料清单，硬件零部件列表 |
| PCB | Printed Circuit Board | 印刷电路板 |
| DFM | Design for Manufacturing | 面向制造的设计，降低量产成本与风险 |
| BMS | Battery Management System | 电池管理系统 |

## BOM 结构（文内量级）

- **执行器**：整机最大头；宇树类 **~2000 元/关节×25–30**；减速器占执行器 **45–50%**，电机 **20–25%**，编码器 **10–15%**。
- **丝杠**：整机 BOM **~20%**。
- **手部**：空心杯 ~30%、触觉 ~40%、减速/丝杠 ~20%、结构 ~10%（文内单手估算）。
- **2 万美元目标**：需 **减关节、共享模块、简化手**；供应商压价仅 **2–3×** 边际，非 10×。

## 分部件降本潜力（策展）

| 子系统 | 文内判断 |
|--------|----------|
| 执行器/关节 | 降本斜率最陡约束在 **机械耦合**；趋势反而 **执行器数量增加** |
| 传感器 | **3–5×** 路径，冗余可随算法减少 |
| 计算/PCB | BOM 占比低，DFM/复用有效；算力芯片短期难大跌 |
| 电池 | 受益 EV 链，增量在封装与 BMS |
| 结构件 | 铸造、注塑、部件整合等 **传统制造曲线** |

## 中美三维框架

| 维度 | 中国 | 美国 |
|------|------|------|
| **供应链** | EV+无人机+消费电子→四大件可组装；端到端密度 | 等待操作智能；大厂投资多来自企业战略而非纯 VC |
| **需求** | 政府采购、场景营销、循环采购等 **创造需求** | 劳动力贵但需机器人 **不改流程即可用** |
| **资本** | 份额+产能优先，省级产业竞争 | 硬件 COGS 不确定抑制过早 mega-factory |

## 开放问题（文内）

- 价值捕获在整机、部署方、部件商还是组合？**尚无明确全球领先者**。
- **混合模式**（美研软件+中制硬件）、关税下 **泰国/墨西哥组装**、中国研究 **逼近前沿** 等均为 2026 观察点。

## 架构与路线图

```mermaid
flowchart TD
    BOM["整机 BOM 构成与降本约束"] --> ACT["执行器 (最大头: 减速器 45-50% · 电机 20-25% · 编码器 10-15%)"]
    BOM --> SCR["丝杠 (整机 BOM ~20%)"]
    BOM --> HAND["灵巧手 (触觉 ~40% · 空心杯 ~30% · 减速丝杠 ~20% · 结构 ~10%)"]
    BOM --> COST["迈向 2 万美元目标: 减关节 + 共享模块 + 简化手 + 传感器 3-5x 减冗余 + PCB DFM"]
    GEO["中美产业三维格局"] --> CN["中国: EV/无人机/消费电子供应链密度 + 创造需求 + 份额产能优先"]
    GEO --> US["美国: 企业战略投资 + 高人工成本需即插即用 + 慎建早期大厂"]
    CN & US --> MIX["混合分工观察点 (软件研发 × 硬件制造 · 区域组装)"]
```

## 为什么重要

- 为Humanoid Hardware 101 · 07：产业与成本地缘研究与工程实践提供明确的方法基线、系统边界与可复现参考。
- 与知识库中相关控制、表征及评测体系交叉印证，便于横向比较优劣与适用前提。

## 核心机制

Humanoid Hardware 101 · 07 产业与成本地缘 — 执行器难 10× 降本；传感器 3–5× 路径；中国靠 EV/无人机/消费电子供应链+产业密度，美国资本偏软件等待操作智能成熟。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [Humanoid Hardware 101 技术地图](./humanoid-hardware-101-technology-map.md)
- [人形硬件选型 Query](../queries/humanoid-hardware-selection.md)
- [集成执行器](./humanoid-hardware-101-integrated-actuators.md)
- [传感与末端](./humanoid-hardware-101-sensing-end-effectors.md)
- [人形量产工程能力](../concepts/humanoid-mass-production-engineering.md) — DFM、良率爬坡、CPK 与可靠性放行（2026 量产叙事补充）
- [具身智能商业护城河与工程验收口径](../concepts/embodied-ai-commercial-moat-engineering-metrics.md) — 将单机 BOM 延伸至 LCC/TCO、带分母可用率、数据有效小时成本与合规证据链

## 参考来源

- [wechat_human_five_humanoid_hardware_101.md](../../sources/blogs/wechat_human_five_humanoid_hardware_101.md)
- [wechat_humanoid_hardware_101_2026-06-01.md](../../sources/raw/wechat_humanoid_hardware_101_2026-06-01.md)
- [wechat_zanehub_humanoid_mass_production_experience.md](../../sources/blogs/wechat_zanehub_humanoid_mass_production_experience.md) — 量产经验与三大核心件工艺

## 推荐继续阅读

- [humanoid-hardware-101-technology-map](./humanoid-hardware-101-technology-map.md)
- [humanoid-hardware-101-integrated-actuators](./humanoid-hardware-101-integrated-actuators.md)
