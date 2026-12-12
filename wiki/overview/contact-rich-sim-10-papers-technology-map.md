---
type: overview
tags: [overview, survey, simulation, contact-rich, vla, technology-map]
status: complete
updated: 2026-12-12
related:
  - ../entities/paper-rapid-vlm-rl.md
  - ../entities/paper-gala.md
  - ../entities/paper-crisp.md
  - ../entities/paper-seeq.md
  - ../entities/paper-skelwam.md
  - ../entities/paper-parts.md
  - ../entities/paper-carf.md
  - ../entities/paper-psr-vla.md
  - ../entities/paper-wm-compositional-cl-benchmark.md
  - ../entities/paper-sim2real-chunk-vla-pipeline.md
  - ../concepts/sim2real.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/blogs/wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md
  - ../../sources/raw/wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md
summary: "具身智能小站 2026-09-21 十篇盘点：并行 VLM 奖励、跨形态 VLA、接触仿真、长时程策略与 sim-to-real 闭环。"
---

# 接触丰富仿真：10 篇论文阅读坐标

> **本页定位**：为 [具身智能小站 · 10 篇盘点](https://mp.weixin.qq.com/s/OCz5OShnrRSeSNb8dcmXDg)（2026-09-21）提供按阅读优先级组织的索引。

## 一句话定义（观点）

**接触丰富操控在仿真里失真，往往不只是「看得不够」——奖励标注吞吐、跨形态几何表征、碰撞几何与接触求解器、以及 sim-to-real 闭环评测需一起读。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言多模态模型 |
| RL | Reinforcement Learning | 强化学习 |
| Sim2Real | Simulation to Real | 仿真到真机迁移 |

## 为什么重要与阅读档位

- 将离散的 10 篇仿真与接触操作论文按「奖励吞吐（深读 RAPID）→ 跨形态/求解（跟进 GALA / CRISP）→ 世界模型与闭环迁移（扫读）」分级索引，避免只看渲染观感而忽略求解与对齐问题。

1. **深读：** [RAPID](../entities/paper-rapid-vlm-rl.md)
2. **跟进：** [GALA](../entities/paper-gala.md)、[CRISP](../entities/paper-crisp.md)
3. **扫读：** 其余 7 篇（见下表）

## 完整索引

| # | 论文 | 开源 | 详情 |
|---|------|------|------|
| 01 | RAPID | **已开源** | [paper-rapid-vlm-rl](../entities/paper-rapid-vlm-rl.md) |
| 02 | GALA | **待发布** | [paper-gala](../entities/paper-gala.md) |
| 03 | CRISP | **已开源** | [paper-crisp](../entities/paper-crisp.md) |
| 04 | SeeQ | **待发布** | [paper-seeq](../entities/paper-seeq.md) |
| 05 | SkelWAM | **待发布** | [paper-skelwam](../entities/paper-skelwam.md) |
| 06 | PARTS | **待发布** | [paper-parts](../entities/paper-parts.md) |
| 07 | CARF | **待发布** | [paper-carf](../entities/paper-carf.md) |
| 08 | PSR-VLA | **待发布** | [paper-psr-vla](../entities/paper-psr-vla.md) |
| 09 | Compositional CL WM Benchmark | **待发布** | [paper-wm-compositional-cl-benchmark](../entities/paper-wm-compositional-cl-benchmark.md) |
| 10 | Sim2Real Chunk VLA Pipeline | **已开源** | [paper-sim2real-chunk-vla-pipeline](../entities/paper-sim2real-chunk-vla-pipeline.md) |

## 核心原理与路线架构图

```mermaid
flowchart TD
    Core["接触丰富仿真核心命题 (2026-09-21 十篇盘点)"] --> Deep["深读: RAPID (并行 VLM 奖励标注吞吐)"]
    Core --> Follow["跟进: GALA / CRISP"]
    Core --> Skim["扫读其余 7 篇: 跨形态 VLA / 接触求解 / 世界模型 / Sim2Real 闭环"]
    Skim --> Sub1["世界模型与表征: SeeQ / SkelWAM / PARTS / CARF / Compositional CL WM Benchmark"]
    Skim --> Sub2["VLA 与真机迁移: PSR-VLA / Sim2Real Chunk VLA Pipeline"]
```

## 工程实践

- **按开源进度先跑已开源栈：** 10 篇中仅 RAPID、CRISP 与 Sim2Real Chunk VLA Pipeline 已开源，其余 7 篇处于待发布状态；仿真调试与奖励标注验证建议先从 RAPID 与 CRISP 入手。
- **区分表示偏差与物理求解偏差：** 排查仿真真机落差时应同时审计世界模型表征（SeeQ/SkelWAM/CARF）和动作块时序衔接。

## 局限与边界

- **索引定位：** 本地图梳理自 2026-09-21 公众号 10 篇盘点索引，各篇实验数值与完整推导见独立 `paper-*` 实体页；来源侧未留存公众号全文原文归档。

## 关联页面

- [sim2real](../concepts/sim2real.md)
- [vla](../methods/vla.md)
- [manipulation](../tasks/manipulation.md)
- [RAPID](../entities/paper-rapid-vlm-rl.md)

## 参考来源

- [wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md](../../sources/blogs/wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md)

## 推荐继续阅读

- [RAPID](../entities/paper-rapid-vlm-rl.md)
- [CRISP](../entities/paper-crisp.md)
- [Sim2Real Chunk VLA Pipeline](../entities/paper-sim2real-chunk-vla-pipeline.md)
