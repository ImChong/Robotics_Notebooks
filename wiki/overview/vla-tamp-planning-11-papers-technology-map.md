---
type: overview
tags: [overview, survey, embodied-ai, vla, tamp, world-model, technology-map]
status: complete
updated: 2026-12-22
related:
  - ../entities/paper-dynin-robotics.md
  - ../entities/paper-lit-latent-interface-training.md
  - ../entities/paper-datafarm.md
  - ../entities/paper-unipart.md
  - ../entities/paper-gripper-magbot.md
  - ../entities/paper-scq-rl.md
  - ../entities/paper-star-vtla.md
  - ../entities/paper-artmanip.md
  - ../entities/paper-foldnet-plus-plus.md
  - ../entities/paper-pelican-sim.md
  - ../entities/paper-evperiscope.md
  - ../methods/vla.md
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/next-inbound-health-20261212-204.md
  - ../../sources/papers/health-next200-108-lit-latent-interface-training.md
  - ../../sources/papers/health_20261212_rank_124_2609_12316.md
  - ../../sources/papers/health-rank500-387-unipart.md
  - ../../sources/papers/next500-20261212-rank-245.md
  - ../../sources/papers/last500-20261212-580.md
  - ../../sources/papers/inbound-next200-052-paper-star-vtla.md
  - ../../sources/papers/artmanip_arxiv_2609_12498.md
  - ../../sources/papers/next-inbound-health-20261212-215.md
  - ../../sources/papers/pelican-sim_arxiv_2609_12036.md
  - ../../sources/papers/next-inbound-health-20261212-209.md
sources:
  - ../../sources/blogs/wechat_embodied_station_11_papers_vla_tamp_planning_2026-09-14.md
summary: "具身智能小站 2026-09-14 十一篇盘点：统一扩散 VLA、LIT 抗捷径、DATAFARM 规划对齐、UniPart、MagBot、SCQ、STAR、ArtManip、FoldNet++、Pelican-Sim、EVPeriscope。"
---

# VLA 微调与规划对齐：11 篇论文阅读坐标

> **本页定位**：为 [公众号 11 篇盘点](https://mp.weixin.qq.com/s/lN98LWBbDN7SmfN_FWcu2A) 提供横切面索引；**11/11 各有独立 `paper-*` 详情节点**，本页不替代单篇深读。

## 一句话定义

**本期主线：规划轨迹能否微调 VLA、视觉捷径如何打破、世界模型如何进入数据与决策闭环。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉-语言-动作策略 |
| TAMP | Task and Motion Planning | 任务与运动规划 |
| WM | World Model | 世界模型 |
| VTLA | Vision-Tactile-Language-Action | 视触语动作模型 |

## 为什么重要

规划轨迹能补足示范覆盖，但策略也可能只学会背景或颜色线索。把约束条件换掉，才能验证它是否读懂了指令。

## 节点索引（11/11）

- [Dynin-Robotics](../entities/paper-dynin-robotics.md) — arXiv:2609.13053（**已开源**） · [原文记录](../../sources/papers/next-inbound-health-20261212-204.md)
- [LIT](../entities/paper-lit-latent-interface-training.md) — arXiv:2609.12641（**已开源**） · [原文记录](../../sources/papers/health-next200-108-lit-latent-interface-training.md)
- [DATAFARM](../entities/paper-datafarm.md) — arXiv:2609.12316（**待发布**） · [原文记录](../../sources/papers/health_20261212_rank_124_2609_12316.md)
- [UniPart](../entities/paper-unipart.md) — arXiv:2609.12898（**已开源**） · [原文记录](../../sources/papers/health-rank500-387-unipart.md)
- [Gripper MagBot](../entities/paper-gripper-magbot.md) — arXiv:2609.12883（**部分开源**） · [原文记录](../../sources/papers/next500-20261212-rank-245.md)
- [SCQ](../entities/paper-scq-rl.md) — arXiv:2609.12749（**待发布**） · [原文记录](../../sources/papers/last500-20261212-580.md)
- [STAR](../entities/paper-star-vtla.md) — arXiv:2609.12549（**待发布**） · [原文记录](../../sources/papers/inbound-next200-052-paper-star-vtla.md)
- [ArtManip](../entities/paper-artmanip.md) — arXiv:2609.12498（**已开源**：[ArtGym](https://github.com/youngcv/artgym)） · [原文记录](../../sources/papers/artmanip_arxiv_2609_12498.md)
- [FoldNet++](../entities/paper-foldnet-plus-plus.md) — arXiv:2609.12433（**待发布**） · [原文记录](../../sources/papers/next-inbound-health-20261212-215.md)
- [Pelican-Sim 1.0](../entities/paper-pelican-sim.md) — arXiv:2609.12036（**部分开源**：占位仓 [ZouShilong1024/Pelican-Sim1.0](https://github.com/ZouShilong1024/Pelican-Sim1.0)，训练栈待发布） · [原文记录](../../sources/papers/pelican-sim_arxiv_2609_12036.md)
- [EVPeriscope](../entities/paper-evperiscope.md) — arXiv:2609.11920（**已开源**，复用） · [原文记录](../../sources/papers/next-inbound-health-20261212-209.md)

## 流程总览

```mermaid
flowchart LR
    Hub["VLA 微调与规划对齐 (11 篇)"]
    Hub --> G1["扩散 VLA 与规划微调: Dynin-Robotics, DATAFARM, SCQ"]
    Hub --> G2["抗视觉捷径与多模态传感: LIT, STAR (VTLA)"]
    Hub --> G3["物体部件与灵巧/柔性操作: UniPart, Gripper MagBot, ArtManip, FoldNet++"]
    Hub --> G4["仿真器与评测平台: Pelican-Sim 1.0, EVPeriscope"]
```

## 工程实践

在相同工作区分别评测指定颜色顺序和自由叠放。Dynin-Robotics 表 5 的前者为 68.5% 对 64.0%，后者为 62.0% 对 63.5%。保留逐项结果，避免宏平均掩盖排序反转。

## 局限与边界

DATAFARM 表 I 区分任务成功和子目标达成，表 II 另测几何约束。子步骤更多次达成不能单独证明整条规划可执行。

## 关联页面

- [VLA（Vision-Language-Action）](../methods/vla.md)
- [Generative World Models](../methods/generative-world-models.md)
- [Imitation Learning](../methods/imitation-learning.md)
- [Manipulation](../tasks/manipulation.md)
- [14 篇灵巧手/WM 地图](./dexterous-wm-humanoid-14-papers-technology-map.md)

## 参考来源

盘点文章用于确定选题和分组。索引中各篇的「原文记录」链接指向本库已通读的论文归档，版本、图表位置和适用条件见对应记录。

- [wechat_embodied_station_11_papers_vla_tamp_planning_2026-09-14.md](../../sources/blogs/wechat_embodied_station_11_papers_vla_tamp_planning_2026-09-14.md)

## 推荐继续阅读

- [VLA 方法页](../methods/vla.md)
- [World Action Models 概念](../concepts/world-action-models.md)
