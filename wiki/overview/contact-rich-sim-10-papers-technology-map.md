---
type: overview
tags: [overview, survey, simulation, contact-rich, vla, technology-map]
status: complete
updated: 2026-12-22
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
original:
  - ../../sources/papers/rapid_vlm_rl_arxiv_2609_21767_fulltext_audit_20261212.md
  - ../../sources/papers/gala_arxiv_2609_21948_fulltext_audit_20261212.md
  - ../../sources/papers/crisp_arxiv_2609_21761.md
  - ../../sources/papers/last500-20261212-583.md
  - ../../sources/papers/skelwam_arxiv_2609_21983.md
  - ../../sources/papers/health-next500-474-parts.md
  - ../../sources/papers/last500-inbound-health-20261212-176.md
  - ../../sources/papers/psr_vla_arxiv_2609_21753.md
  - ../../sources/papers/wm_compositional_cl_benchmark_arxiv_2609_22055.md
  - ../../sources/papers/last500-20261212-597.md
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

| # | 论文 | 开放情况（收录时） | 详情 | 原文记录 |
|---|------|------|------|---|
| 01 | RAPID | 声明发布，归档未核到代码 | [paper-rapid-vlm-rl](../entities/paper-rapid-vlm-rl.md) | [2609.21767](../../sources/papers/rapid_vlm_rl_arxiv_2609_21767_fulltext_audit_20261212.md) |
| 02 | GALA | **待发布** | [paper-gala](../entities/paper-gala.md) | [2609.21948](../../sources/papers/gala_arxiv_2609_21948_fulltext_audit_20261212.md) |
| 03 | CRISP | **已开源** | [paper-crisp](../entities/paper-crisp.md) | [2609.21761](../../sources/papers/crisp_arxiv_2609_21761.md) |
| 04 | SeeQ | **待发布** | [paper-seeq](../entities/paper-seeq.md) | [2609.22085](../../sources/papers/last500-20261212-583.md) |
| 05 | SkelWAM | **待发布** | [paper-skelwam](../entities/paper-skelwam.md) | [2609.21983](../../sources/papers/skelwam_arxiv_2609_21983.md) |
| 06 | PARTS | **待发布** | [paper-parts](../entities/paper-parts.md) | [2609.21788](../../sources/papers/health-next500-474-parts.md) |
| 07 | CARF | **待发布** | [paper-carf](../entities/paper-carf.md) | [2609.21982](../../sources/papers/last500-inbound-health-20261212-176.md) |
| 08 | PSR-VLA | **待发布** | [paper-psr-vla](../entities/paper-psr-vla.md) | [2609.21753](../../sources/papers/psr_vla_arxiv_2609_21753.md) |
| 09 | Compositional CL WM Benchmark | **待发布** | [paper-wm-compositional-cl-benchmark](../entities/paper-wm-compositional-cl-benchmark.md) | [2609.22055](../../sources/papers/wm_compositional_cl_benchmark_arxiv_2609_22055.md) |
| 10 | Sim2Real Chunk VLA Pipeline | **已开源** | [paper-sim2real-chunk-vla-pipeline](../entities/paper-sim2real-chunk-vla-pipeline.md) | [2609.21817](../../sources/papers/last500-20261212-597.md) |

## 核心原理与路线架构图

```mermaid
flowchart TD
    Core["接触丰富仿真核心命题 (2026-09-21 十篇盘点)"] --> Deep["深读: RAPID (并行 VLM 奖励标注吞吐)"]
    Core --> Follow["跟进: GALA / CRISP"]
    Core --> Skim["扫读其余 7 篇: 跨形态 VLA / 接触求解 / 世界模型 / Sim2Real 闭环"]
    Skim --> Sub1["世界模型与表征: SeeQ / SkelWAM / PARTS / CARF / Compositional CL WM Benchmark"]
    Skim --> Sub2["VLA 与真机迁移: PSR-VLA / Sim2Real Chunk VLA Pipeline"]
```

## 为什么重要

RAPID 解决并行仿真里的奖励标注瓶颈，CRISP 研究几何与接触求解。两类优化都能影响最终训练结果，排查时要分开。

## 工程实践

固定初始姿态和动作回放，先按 CRISP 的插接问题比较穿透深度，再固定接触模型，比较 RAPID 的标注请求数与训练耗时。若奖励吞吐提高而穿透分布未变，应把收益记在训练效率一栏。

## 局限与边界

GALA 表中的跨形态迁移成绩依赖具体训练与测试本体。仿真插孔的几何误差、奖励标注速度和真机操作成功率没有共同分母。RAPID 论文列出仓库，原文复核时未能匿名获取其实现。

## 关联页面

- [sim2real](../concepts/sim2real.md)
- [vla](../methods/vla.md)
- [manipulation](../tasks/manipulation.md)
- [RAPID](../entities/paper-rapid-vlm-rl.md)

## 参考来源

盘点文章用于确定选题和分组。索引中各篇的「原文记录」链接指向本库已通读的论文归档，版本、图表位置和适用条件见对应记录。

- [wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md](../../sources/blogs/wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md)

## 推荐继续阅读

- [RAPID](../entities/paper-rapid-vlm-rl.md)
- [CRISP](../entities/paper-crisp.md)
- [Sim2Real Chunk VLA Pipeline](../entities/paper-sim2real-chunk-vla-pipeline.md)
