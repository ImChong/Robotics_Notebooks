---
type: entity
project_id: core-matter-state-of-physical-ai-2026
project: https://stateofphysical.ai/
tags: [physical-ai, robotics, deployment, hardware, robot-data, industrial-robotics]
status: complete
updated: 2026-12-03
summary: "Core Matter 的年度物理智能产业报告，用模型评测、部署阶段、硬件供应链、数据基础设施与融资口径解释规模化落地，并给出待验证的 2027 年预测。"
original: ../../sources/sites/core-matter-state-of-physical-ai-2026.md
sources:
  - ../../sources/sites/core-matter-state-of-physical-ai-2026.md
related:
  - ../overview/physical-ai.md
  - ../comparisons/robotics-training-data-market-2027.md
  - ../methods/robot-learning-data-pipelines.md
  - ../tasks/teleoperation.md
  - ../overview/humanoid-hardware-101-supply-chain-economics.md
  - ./bloomberg-primer-humanoid-hype-reality-2026.md
---

# State of Physical AI 2026 / 2026 年物理智能产业报告

## 一句话定义

Core Matter 于 2026-12-01 发布的 56 页产业报告，从智能、部署、硬件、数据与基础设施、资本、2027 展望六部分追踪物理智能的规模化成本；它是独立研究机构汇编的行业观察，不是统一实验或可直接复现的部署基准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| LLM | Large Language Model | 报告引用机器人任务榜单中的通用语言模型 |
| API | Application Programming Interface | 以服务调用方式接入机器人模型 |
| BOM | Bill of Materials | 物料成本口径，不等于售价或全生命周期成本 |
| MTBI | Mean Time Between Interventions | 在明确人工介入定义后，以运行时长衡量干预频度 |
| IPO | Initial Public Offering | 首次公开发行，不能和私募新股融资额简单相加 |

## 为什么重要

模型在基准上的任务成绩、客户实际持续使用、硬件成本随量变化是三类不同证据。报告把它们放在同一框架下，但不能将模型榜单、整机出货量或融资增长当作客户工位交付的替代指标。

## 核心原理：六部分与证据口径

| 部分 | 报告观察与读法 |
|---|---|
| 智能（p.3–11） | 汇总真机对比、接触评测和机器人模型服务价格。排行榜要带任务和控制接口读；p.11 的约 2 美元/小时是报告列举的 API 起价，不是单台机器人总运行成本。 |
| 部署（p.12–27） | 追踪器区分协议、试点、 rollout、常态使用及扩张/续约；p.13 是 25 个客户具名且阶段有日期的项目，其中 6 个常态使用、3 个扩张或续约。p.14 的 2026 上半年 20,000+ 人形出货是估计。p.17–27 各看一个垂直行业，不能从示例推断普及率。 |
| 硬件（p.28–39） | p.29 估算某基础 Unitree G1 的零部件成本中约 66% 来自执行器；p.31 的单轴成本下降 53% 是乐聚案例，433 美元降至 202 美元（关节模块加驱动板，2025 年为关联方价格）。 |
| 基础设施（p.40–45） | p.41 观察数据供应商开始运营机器人，部署方也自建数据生产；p.42 强调仿真要重现与任务行为相关的物理机制，不止外观相似。 |
| 资本（p.46–52） | p.47 按该报告的 Capital Ledger 口径，至少 5,000 万美元的融资金额合计 435 亿美元，相对 2025 年全年的 165 亿美元约为 2.6 倍；不是轮数增长；2025 取全年、2026 截至 11 月 30 日。融资不能证明工位盈利。 |
| 展望（p.53–55） | 作者列出九条待核验的 2027 预测，包括付费部署案例、运行时长/人工介入披露与单轴成本；不得当作已发生事实。 |

```mermaid
flowchart LR
  Evidence["论文与榜单、公司披露、行业追踪器"] --> Split["分别核对模型、部署、BOM 与融资口径"]
  Split --> Test["筛出可现场核验的工位指标"]
  Test --> Data["记录失败、人工干预与有效数据"]
  Data --> Improve["更新策略或工位流程，再验收"]
  Split --> Forecast["保留可在 2027 年复查的预测"]
```

该图是本库对报告证据与复查路径的整理，不是发布方的可执行系统。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

1. **别从榜单跳到采购。** 在相同工位、目标物件范围与班次下，把单次完成、持续良品数、安全停止和人工接管分别记录，再比较供应商。可结合 [机器人训练数据管线](../methods/robot-learning-data-pipelines.md) 和 [遥操作](../tasks/teleoperation.md) 记录介入时的观测、命令和结果。
2. **以有效产出为分母。** 对同一计时窗，可用计入折旧、人工、维护和能耗的总成本除以验收合格任务数。另列任务范围、运行时长、干预口径、失败后复位及样本量，防止把低产出但便宜的工位误判为低成本。该口径是工程建议，不是报告公开的统一算例。
3. **按场景核对数据权利和物理量。** 试点采回的视频、动作、本体和接触状态能否用于训练，取决于同步、标注、训练许可和留出测试，不由采集量单独决定。

## 局限与风险

- 部署样本是可见披露，具名或日期清楚的项目更容易纳入；9/25 不是全行业量产率，也未证明同一任务的长期收益。
- 组件估算、整机售价、实际采购价、工位部署与维护是不同分母。融资数据也可能来自披露或报道，时间窗口及已交割状态需复查。
- 官方在线阅读器可阅全篇；PDF 下载入口要求邮箱并同意订阅。未登记邮箱、未取得受限 tracker，也未以行业报告替代上游原始实验核验。
- 无可运行的官方算法源码；源码运行时序图不适用。

## 关联页面

- [Physical AI 技术框架](../overview/physical-ai.md)
- [机器人训练数据市场与采购](../comparisons/robotics-training-data-market-2027.md)
- [机器人数据管线](../methods/robot-learning-data-pipelines.md) · [遥操作](../tasks/teleoperation.md)
- [人形硬件供应链与经济性](../overview/humanoid-hardware-101-supply-chain-economics.md)
- [Bloomberg Primer：人形机器人现实差距](./bloomberg-primer-humanoid-hype-reality-2026.md)

## 参考来源

- [Core Matter 原始报告与页码索引](../../sources/sites/core-matter-state-of-physical-ai-2026.md)

## 推荐继续阅读

- [报告全文阅读器](https://stateofphysical.ai/)
- [报告分章节导航](https://stateofphysical.ai/reports/state-of-physical-ai-2026/explore)
- [Michelle Sun 发布原文](https://read.corematter.com/p/state-of-physical-ai-2026)
