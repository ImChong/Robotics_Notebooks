---
type: overview
tags: [overview, world-models, gwm, wam, technology-map, shengshu]
status: complete
updated: 2026-12-22
related:
  - ../entities/paper-gwm-first-principles.md
  - ../concepts/functional-taxonomy-world-models.md
  - ../concepts/world-action-models.md
  - ../entities/paper-motubrain.md
  - ../entities/paper-wam-realtime-async.md
  - ../entities/paper-motus2.md
  - ../methods/generative-world-models.md
original:
  - ../../sources/blogs/worldlabs_functional_taxonomy_world_models.md
  - ../../sources/papers/gwm-first-principles-exact-author-manuscript-2026.md
  - ../../sources/papers/motubrain_arxiv_2604_27792.md
  - ../../sources/papers/wam_realtime_async_arxiv_2608_01880.md
  - ../../sources/papers/motus2_arxiv_2608_30237.md
sources:
  - ../../sources/blogs/worldlabs_functional_taxonomy_world_models.md
  - ../../sources/papers/gwm-first-principles-exact-author-manuscript-2026.md
  - ../../sources/papers/motubrain_arxiv_2604_27792.md
  - ../../sources/papers/wam_realtime_async_arxiv_2608_01880.md
  - ../../sources/papers/motus2_arxiv_2608_30237.md
  - ../../sources/blogs/wechat_embodied_station_gwm_closed_loop_2026-09-10.md
  - ../../sources/raw/wechat_embodied_station_gwm_closed_loop_2026-09-10.md
summary: "依据具身智能之心 2026-09-10 盘点，把 Fei-Fei 功能分类、生数 GWM 第一性原理报告与 Motubrain/RTC/Motus2 读成「定义双轴 + L3 闭环 + 部署与自进化」五节点。"
---

# GWM 闭环：5 篇资料阅读坐标

> **本页定位**：为 [具身智能之心 · 世界模型闭环收拢](https://mp.weixin.qq.com/s/2J1bmGFOL2yC8IvUURBAAg)（2026-09-10）提供 **按五类资料组织的阅读坐标**；方法细节见各 `paper-*` / 概念页。

## 一句话定义

**世界模型术语虽乱，但闭环正在收拢：先用 Fei-Fei 输出三分消歧，再用生数 GWM 报告钉「理解–想象–行动」分级与数据金字塔，最后用 Motubrain + RTC + Motus2 展示 L3 从训练、部署到自进化的工程纵深。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| GWM | General World Model | 生数第一性原理闭环框架 |
| WAM | World Action Model | L3 可行动世界策略 |
| RTC | Real-Time Chunking | 异步 chunk 部署策略 |
| MoT | Mixture-of-Transformers | 多模态共享状态架构 |

## 为什么重要

- 文内同时引用 **概念博客、技术报告、三篇 arXiv 级实例**，读者易把 L 级、D 级与产品名混为一谈。
- **5 份材料各有一页**：概念、技术报告与三篇 arXiv 可分别点开核对，不必从公众号转述里反推。

## 流程总览

```mermaid
flowchart TB
  FT["01 功能分类\nRenderer / Simulator / Planner"]
  GWM["02 GWM 第一性原理\nL1–L5 + D1–D5 + MoT"]
  MB["03 Motubrain\nL3 WAM 产品"]
  RTC["04 WAM 实时异步\nRTC 部署实证"]
  M2["05 Motus2\n三接口 + MBRL 自进化"]
  FT --> GWM
  GWM --> MB
  GWM --> RTC
  GWM --> M2
  RTC --> DEP["核对实时执行窗口"]
  M2 --> TRAIN["核对反馈如何用于更新"]
```

## 分组索引

| # | 资料 | 节点类型 | 开源（入库日） | 详情 |
|---|------|----------|---------------|------|
| 01 | A Functional Taxonomy of World Models | 概念 | 博客，未开源 | [functional-taxonomy-world-models](../concepts/functional-taxonomy-world-models.md) |
| 02 | General World Models from First-Principles | 技术报告 | 手稿/演讲；无 arXiv | [paper-gwm-first-principles](../entities/paper-gwm-first-principles.md) |
| 03 | Motubrain | 论文 2604.27792 | 仓占位 | [paper-motubrain](../entities/paper-motubrain.md) |
| 04 | World Action Models in Real Time | 论文 2608.01880 | 论文+博客 | [paper-wam-realtime-async](../entities/paper-wam-realtime-async.md) |
| 05 | Motus2 | 论文 2608.30237 | 未开源 | [paper-motus2](../entities/paper-motus2.md) |

## 工程实践

按时间戳检查一个动作块。实时 WAM 论文的双臂实验以 10 Hz 控制，预测 24 步，每次执行 4 步，估计延迟占 8 步。对齐新旧动作块时，先标出已经提交的前缀，再比较其余部分的跟踪误差。把推理等待算成可自由改写的动作，会低估实际延迟。

## 局限

图示按阅读问题分支。Motubrain、实时 WAM 和 Motus2 各有实验设置，不能当成同一套系统连续升级的消融。GWM 手稿中的 L 级表示能力，D 级表示经验数据的对齐程度，作者没有给出 L4 和 L5 的完整系统验证。

## 关联页面

- [World Action Models](../concepts/world-action-models.md)
- [生成式世界模型](../methods/generative-world-models.md)
- [Data Pyramid 综述](../entities/paper-data-pyramid-embodied-manipulation.md) — 与生数 D1–D5 **勿混层号**

## 参考来源

[World Labs 功能分类](../../sources/blogs/worldlabs_functional_taxonomy_world_models.md) · [GWM 作者手稿](../../sources/papers/gwm-first-principles-exact-author-manuscript-2026.md) · [Motubrain](../../sources/papers/motubrain_arxiv_2604_27792.md) · [实时 WAM](../../sources/papers/wam_realtime_async_arxiv_2608_01880.md) · [Motus2](../../sources/papers/motus2_arxiv_2608_30237.md)

- [wechat_embodied_station_gwm_closed_loop_2026-09-10.md](../../sources/blogs/wechat_embodied_station_gwm_closed_loop_2026-09-10.md)

## 推荐继续阅读

- [腾讯科技 · 世界模型问题反而更多](../../sources/blogs/wechat_tencent_world_model_questions_2026-09-05.md) — 另一套 WM 路线盘点
