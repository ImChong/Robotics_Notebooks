---
type: overview
tags: [overview, survey, vla, technology-map, duomo-space]
status: complete
updated: 2026-12-11
related:
  - ../entities/paper-gigabrain-0-7.md
  - ../entities/paper-reflexvla.md
  - ../entities/paper-vitar.md
  - ../entities/paper-structrl.md
  - ../entities/paper-robo-dopamine-2.md
  - ../entities/paper-core-vla-counterfactual-realignment.md
  - ../entities/paper-forceu-vla.md
  - ../entities/paper-ecovla.md
  - ../entities/paper-specvla.md
  - ../entities/paper-vla-bit-flip-attacks-int8.md
  - ../entities/paper-phaselora.md
  - ../entities/paper-pace-phase-progress-vla.md
  - ../entities/paper-remember-smarter-vla-memory.md
  - ../entities/paper-evoscene-vla.md
  - ../overview/vla-weekly-trends-2026-08-10-part1-technology-map.md
  - ../overview/vla-weekly-trends-2026-08-10-part3-technology-map.md
  - ../methods/vla.md
sources:
  - ../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part4.md
summary: "多模空间 2026-09-27 策展：2026.08.10–08.16 一周 VLA 第四篇 14 论文——恢复、低延迟、端边协同、安全与长程信用。"
---

# 一周 VLA 研究趋势（2026.08.10–08.16 · 第四篇）

> **本页定位**：为 [多模空间公众号第四篇盘点](https://mp.weixin.qq.com/s/Eae0_0kuz-Hz8mmbpK3qBA) 提供横切面索引；**14/14 各有独立 canonical 详情节点**（10× 新建 `paper-*` + 4× 复用），本页不替代单篇深读。

## 一句话定义（观点）

**第四篇主线：VLA 从「能做完静态任务」走向「可恢复、可部署、可长程」——过程奖励、推理期重对齐、端边/推测加速、量化安全与 scene belief 记忆。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| PRM | Process Reward Model | 过程/进度奖励 |
| LoRA | Low-Rank Adaptation | 低秩适配 |

## 为什么重要

- 本周报单篇体量大且覆盖「架构恢复—部署安全—长程记忆」三段；若直接顺读原文难以看清 14 篇工作在部署链条上的位置，本图提供 14/14 独立 canonical 详情页入口（10 新建 + 4 复用）。

## 节点索引（14/14）

### 架构 · 恢复 · 模态

- [GigaBrain-0.7](../entities/paper-gigabrain-0-7.md) — arXiv:2608.15875（复用）
- [Robo-Dopamine 2.0](../entities/paper-robo-dopamine-2.md) — arXiv:2608.15680
- [CoRe](../entities/paper-core-vla-counterfactual-realignment.md) — arXiv:2608.14822
- [ReflexVLA](../entities/paper-reflexvla.md) — arXiv:2608.14379（复用）
- [ForceU-VLA](../entities/paper-forceu-vla.md) — arXiv:2608.15009
- [ViTaR](../entities/paper-vitar.md) — arXiv:2608.15816（复用）

### 部署 · 安全

- [EcoVLA](../entities/paper-ecovla.md) — arXiv:2608.15502
- [SpecVLA](../entities/paper-specvla.md) — arXiv:2608.15636
- [VLA Bit-Flip Attacks](../entities/paper-vla-bit-flip-attacks-int8.md) — arXiv:2608.15475

### 训练 · 长程

- [StructRL](../entities/paper-structrl.md) — arXiv:2608.15139（复用）
- [PhaseLoRA](../entities/paper-phaselora.md) — arXiv:2608.15285
- [PACE（VLA 长程信用）](../entities/paper-pace-phase-progress-vla.md) — arXiv:2608.15026
- [Remember Smarter](../entities/paper-remember-smarter-vla-memory.md) — arXiv:2608.15269
- [EvoScene-VLA](../entities/paper-evoscene-vla.md) — arXiv:2605.21862


## 核心原理与路线架构图

```mermaid
flowchart LR
    Hub["一周 VLA 研究趋势 08.10–08.16 · 第四篇 (14 篇)"]
    Hub --> D1["架构·恢复·模态 (6): GigaBrain-0.7, Robo-Dopamine 2.0, CoRe, ReflexVLA, ForceU-VLA, ViTaR"]
    Hub --> D2["部署·安全 (3): EcoVLA, SpecVLA, VLA Bit-Flip Attacks"]
    Hub --> D3["训练·长程 (5): StructRL, PhaseLoRA, PACE, Remember Smarter, EvoScene-VLA"]
```

## 工程实践

- **从「能做」转向「可恢复与低延迟」：** 落地评测优先关注推理期纠偏（CoRe/ReflexVLA）、端边/推测解码加速（EcoVLA/SpecVLA）及 INT8 量化鲁棒性（VLA Bit-Flip Attacks），避免只优化静态成功率。
- **跨期协同阅读：** 与 [第一篇](./vla-weekly-trends-2026-08-10-part1-technology-map.md)、[第三篇](./vla-weekly-trends-2026-08-10-part3-technology-map.md) 联读可覆全周主线。

## 局限与边界

- **索引定位与待深读边界：** 来源 `wechat_duomo_vla_weekly_trends_2026-08-10_part4.md` 标明各篇深度论文表格尚未逐篇核对原文，且原始抓取目录仅留存链接占位，具体算法数值需以各独立 `paper-*` 实体页为准。

## 与同系列的关系

- [第一篇技术地图](./vla-weekly-trends-2026-08-10-part1-technology-map.md)（21 篇）、[第三篇](./vla-weekly-trends-2026-08-10-part3-technology-map.md)（12 篇）与本篇 **arXiv 不重叠**（除复用的 GigaBrain / Reflex / ViTaR / StructRL 已在其他 ingest 出现）。

## 关联页面

- [VLA（Vision-Language-Action）](../methods/vla.md)
- [GigaBrain-0.7](../entities/paper-gigabrain-0-7.md)
- [ReflexVLA](../entities/paper-reflexvla.md)
- [SpecVLA](../entities/paper-specvla.md)

## 参考来源

- [wechat_duomo_vla_weekly_trends_2026-08-10_part4.md](../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part4.md)

## 推荐继续阅读

- [Robo-Dopamine 2.0](../entities/paper-robo-dopamine-2.md)
- [VLA Bit-Flip Attacks](../entities/paper-vla-bit-flip-attacks-int8.md)
- [EvoScene-VLA](../entities/paper-evoscene-vla.md)
