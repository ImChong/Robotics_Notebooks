---
type: overview
tags: [manipulation, category-hub, survey, data-scaling, imitation-learning]
status: complete
updated: 2026-09-15
summary: "T-RO 5 篇精选 · 01 数据规模化（1 篇）— 任务/本体/演示者三维多样性如何影响操作 scaling？"
related:
  - ./tro-manip-5-papers-technology-map.md
  - ./tro-manip-category-02-representation.md
  - ../entities/paper-tro-manip-01-diversity-scaling.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/tro_manip_5_papers_catalog.md
sources:
  - ../../sources/blogs/wechat_shenlan_tro_manip_5_papers_survey.md
  - ../../sources/papers/tro_manip_5_papers_catalog.md
---

# T-RO 分类 01：数据规模化

## 一句话定义

> **分类页**：对应 [深蓝具身智能 · T-RO 2026 操作学习精选](https://mp.weixin.qq.com/s/nswA-jCGC3kr9iQjhRRuXQ) 的 **01 数据规模化** 分组；总地图见 [T-RO 5 篇技术地图](./tro-manip-5-papers-technology-map.md)。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| IL | Imitation Learning | 模仿学习 / 从演示学习 |
| LfD | Learning from Demonstrations | 与 IL 同义的不同叫法 |
| OOD | Out-of-Distribution | 分布外泛化与鲁棒性 |

## 为什么重要：核心问题

**操作数据 scaling 时，「多样性」究竟指什么？** 须拆解 **任务（做什么）、本体（哪款机器人）、演示者（谁示教）** 三个正交维度，而非笼统堆数据量。

## 本组论文（1 篇）

| # | 工作 | Wiki 实体 | Source |
|---|------|-----------|--------|
| 01 | Is Diversity All You Need | [paper-tro-manip-01-diversity-scaling.md](../entities/paper-tro-manip-01-diversity-scaling.md) | [source](../../sources/papers/tro_manip_survey_01_diversity_scaling.md) |

## 核心原理：架构与路线图

```mermaid
flowchart LR
    Q["操作数据 Scaling 核心问题: 多样性拆解"] --> D1["任务维度 (做什么)"]
    Q --> D2["本体维度 (哪款机器人)"]
    Q --> D3["演示者维度 (谁示教)"]
    D1 --> P["Is Diversity All You Need (IL / LfD)"]
    D2 --> P
    D3 --> P
    P --> G["OOD 泛化与鲁棒性评估"]
```

## 工程实践与复用建议

- **使用与检索入口：** 对照本页核心机制与关联实体节点，在实际工程与实验复现中按对应具体项目与源码入口核对参数与接口边界。

## 局限与风险

- **适用边界：** 本页归纳受限于所引用原始论文、文档或开源仓库在入库时点披露的实验范围与实现公开度，跨任务/跨平台外推需补充独立验证。

## 关联页面

- [T-RO 5 篇技术地图](./tro-manip-5-papers-technology-map.md)
- [三维与手物表征](./tro-manip-category-02-representation.md)
- [Behavior Cloning](../methods/behavior-cloning.md)

## 参考来源

- [wechat_shenlan_tro_manip_5_papers_survey.md](../../sources/blogs/wechat_shenlan_tro_manip_5_papers_survey.md)
- [tro_manip_5_papers_catalog.md](../../sources/papers/tro_manip_5_papers_catalog.md)

## 推荐继续阅读

- [Manipulation](../tasks/manipulation.md)
