---
type: overview
tags: [overview, survey, embodied-ai, vlm, manipulation, technology-map]
status: complete
updated: 2026-12-22
related:
  - ../entities/paper-jepa-policy.md
  - ../entities/paper-show-harness.md
  - ../entities/paper-duet-dino.md
  - ../entities/paper-semigroup-jepa.md
  - ../entities/paper-swingbot.md
  - ../entities/paper-assembling-two-parts-in-one-hand.md
  - ../entities/paper-instantmimic.md
  - ../entities/paper-gta-2.md
  - ../entities/paper-pccdiffuser.md
  - ../entities/paper-no-free-checker.md
  - ../entities/paper-underwater-quadruped-attitude-control.md
  - ../methods/imitation-learning.md
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/jepa-policy_arxiv_2609_09630.md
  - ../../sources/papers/show-harness_arxiv_2609_10522.md
  - ../../sources/papers/duet-dino_arxiv_2609_10506.md
  - ../../sources/papers/inbound200-20261212-274-paper-semigroup-jepa.md
  - ../../sources/papers/inbound200-20261212-281-paper-swingbot.md
  - ../../sources/papers/assembling-two-parts-in-one-hand_arxiv_2609_10137.md
  - ../../sources/papers/health-next200-107-instantmimic.md
  - ../../sources/papers/next500-20261212-rank-249.md
  - ../../sources/papers/next500-20261212-rank-309.md
  - ../../sources/papers/health-next500-434-no-free-checker.md
  - ../../sources/papers/underwater-quadruped-attitude-control_arxiv_2609_09217.md
sources:
  - ../../sources/blogs/wechat_embodied_station_11_papers_vlm_manipulation_2026-09-10.md
summary: "具身智能小站 2026-09-10 十一篇盘点阅读坐标：低延迟模仿、VLM 微动作、跨视角 latent 规划、物理泛化 WM、人形荡杠、单手装配、GPU RL、多 VLM 技能合成、连续体规划、verifier 综述、水下四足。"
---

# VLM 控制与灵巧操作：11 篇论文阅读坐标

> **本页定位**：为 [公众号 11 篇盘点](https://mp.weixin.qq.com/s/nVdJLZxEXzWSfkKohM7mxg) 提供横切面索引；**11/11 各有独立 `paper-*` 详情节点**，本页不替代单篇深读。

## 一句话定义

这十一篇论文分别讨论视觉表征如何参与动作预测、动作搜索和结果验证，可按控制时延与任务终点选择阅读顺序。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLM | Vision-Language Model | 视觉-语言模型 |
| JEPA | Joint Embedding Predictive Architecture | 联合嵌入预测架构 |
| WM | World Model | 世界模型 |
| CEM | Cross-Entropy Method | 交叉熵方法规划 |

## 节点索引（11/11）

- [JEPA Policy](../entities/paper-jepa-policy.md) — arXiv:2609.09630（**已开源**） · [原文记录](../../sources/papers/jepa-policy_arxiv_2609_09630.md)
- [Show-Harness](../entities/paper-show-harness.md) — arXiv:2609.10522（**已开源**） · [原文记录](../../sources/papers/show-harness_arxiv_2609_10522.md)
- [DUET-DINO](../entities/paper-duet-dino.md) — arXiv:2609.10506（**待发布**） · [原文记录](../../sources/papers/duet-dino_arxiv_2609_10506.md)
- [Semigroup-JEPA](../entities/paper-semigroup-jepa.md) — arXiv:2609.10464（**已开源**） · [原文记录](../../sources/papers/inbound200-20261212-274-paper-semigroup-jepa.md)
- [SwingBot](../entities/paper-swingbot.md) — arXiv:2609.10283（**待发布**） · [原文记录](../../sources/papers/inbound200-20261212-281-paper-swingbot.md)
- [单手双件装配](../entities/paper-assembling-two-parts-in-one-hand.md) — arXiv:2609.10137（**待发布**） · [原文记录](../../sources/papers/assembling-two-parts-in-one-hand_arxiv_2609_10137.md)
- [InstantMimic](../entities/paper-instantmimic.md) — arXiv:2609.09821（**待发布**） · [原文记录](../../sources/papers/health-next200-107-instantmimic.md)
- [GTA-2](../entities/paper-gta-2.md) — arXiv:2609.09808（**待发布**） · [原文记录](../../sources/papers/next500-20261212-rank-249.md)
- [PccDiffuser](../entities/paper-pccdiffuser.md) — arXiv:2609.09745（**已开源**） · [原文记录](../../sources/papers/next500-20261212-rank-309.md)
- [No Free Checker](../entities/paper-no-free-checker.md) — arXiv:2609.09250（**部分开源**） · [原文记录](../../sources/papers/health-next500-434-no-free-checker.md)
- [水下四足姿态控制](../entities/paper-underwater-quadruped-attitude-control.md) — arXiv:2609.09217（**部分开源**） · [原文记录](../../sources/papers/underwater-quadruped-attitude-control_arxiv_2609_09217.md)

## 流程总览

```mermaid
flowchart LR
    Hub["VLM 控制与灵巧操作 (11 篇: 更快更稳)"]
    Hub --> P1["低延迟模仿与跨视角 Latent 规划: JEPA Policy, DUET-DINO, InstantMimic"]
    Hub --> P2["VLM 微动作接口与技能合成: Show-Harness, GTA-2"]
    Hub --> P3["物理接地 WM 与特种控制: Semigroup-JEPA, SwingBot, 单手双件装配, PccDiffuser, 水下四足"]
    Hub --> P4["Verifier 与可复现评测: No Free Checker"]
```

## 为什么重要

预测视觉表征既可以作为训练监督，也可以在部署时用于搜索动作。两种方案的推理开销和失效位置不同。

## 工程实践

沿 JEPA Policy 追踪动作块与未来表征的联合监督，再看 DUET-DINO 如何用侧视和腕部视图为候选动作评分。分开记录表征计算、候选搜索、控制下发的耗时和抓取结果。

## 局限与边界

DUET-DINO 在 RoboLab 报告的到达、斜向到达和抓取抬升分别为 92%、72.5% 和 60%。改变任务终点就会改变成功条件，不宜用到达成功率代替抓取表现。

## 关联页面

- [JEPA Policy](../entities/paper-jepa-policy.md) · [Show-Harness](../entities/paper-show-harness.md)
- [模仿学习 (Imitation Learning)](../methods/imitation-learning.md)
- [Generative World Models](../methods/generative-world-models.md)
- [Manipulation](../tasks/manipulation.md)
- [开源可复现性 9 篇地图](./open-source-reproducibility-9-papers-technology-map.md)

## 参考来源

盘点文章用于确定选题和分组。索引中各篇的「原文记录」链接指向本库已通读的论文归档，版本、图表位置和适用条件见对应记录。

- [wechat_embodied_station_11_papers_vlm_manipulation_2026-09-10.md](../../sources/blogs/wechat_embodied_station_11_papers_vlm_manipulation_2026-09-10.md)

## 推荐继续阅读

- [模仿学习](../methods/imitation-learning.md)
- [Generative World Models](../methods/generative-world-models.md)
