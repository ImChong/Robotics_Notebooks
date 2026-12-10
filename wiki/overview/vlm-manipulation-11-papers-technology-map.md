---
type: overview
tags: [overview, survey, embodied-ai, vlm, manipulation, technology-map]
status: complete
updated: 2026-09-10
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
sources:
  - ../../sources/blogs/wechat_embodied_station_11_papers_vlm_manipulation_2026-09-10.md
summary: "具身智能小站 2026-09-10 十一篇盘点阅读坐标：低延迟模仿、VLM 微动作、跨视角 latent 规划、物理泛化 WM、人形荡杠、单手装配、GPU RL、多 VLM 技能合成、连续体规划、verifier 综述、水下四足。"
---

# VLM 控制与灵巧操作：11 篇论文阅读坐标

> **本页定位**：为 [公众号 11 篇盘点](https://mp.weixin.qq.com/s/nVdJLZxEXzWSfkKohM7mxg) 提供横切面索引；**11/11 各有独立 `paper-*` 详情节点**，本页不替代单篇深读。

## 一句话观点

**本期主线是「更快更稳」：低延迟策略、可解释 VLM 接口、物理接地世界模型与可复现 verifier/平台。**

## 一句话定义

**VLM 控制与灵巧操作：11 篇论文阅读坐标**：具身智能小站 2026-09-10 十一篇盘点阅读坐标：低延迟模仿、VLM 微动作、跨视角 latent 规划、物理泛化 WM、人形荡杠、单手装配、GPU RL、多 VLM 技能合成、连续体规划、verifier 综述、水下四足。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLM | Vision-Language Model | 视觉-语言模型 |
| JEPA | Joint Embedding Predictive Architecture | 联合嵌入预测架构 |
| WM | World Model | 世界模型 |
| CEM | Cross-Entropy Method | 交叉熵方法规划 |

## 节点索引（11/11）

- [JEPA Policy](../entities/paper-jepa-policy.md) — arXiv:2609.09630（**已开源**）
- [Show-Harness](../entities/paper-show-harness.md) — arXiv:2609.10522（**已开源**）
- [DUET-DINO](../entities/paper-duet-dino.md) — arXiv:2609.10506（**待发布**）
- [Semigroup-JEPA](../entities/paper-semigroup-jepa.md) — arXiv:2609.10464（**已开源**）
- [SwingBot](../entities/paper-swingbot.md) — arXiv:2609.10283（**待发布**）
- [单手双件装配](../entities/paper-assembling-two-parts-in-one-hand.md) — arXiv:2609.10137（**待发布**）
- [InstantMimic](../entities/paper-instantmimic.md) — arXiv:2609.09821（**待发布**）
- [GTA-2](../entities/paper-gta-2.md) — arXiv:2609.09808（**待发布**）
- [PccDiffuser](../entities/paper-pccdiffuser.md) — arXiv:2609.09745（**已开源**）
- [No Free Checker](../entities/paper-no-free-checker.md) — arXiv:2609.09250（**部分开源**）
- [水下四足姿态控制](../entities/paper-underwater-quadruped-attitude-control.md) — arXiv:2609.09217（**部分开源**）

## 架构与路线图

```mermaid
flowchart LR
    Hub["VLM 控制与灵巧操作 (11 篇: 更快更稳)"]
    Hub --> P1["低延迟模仿与跨视角 Latent 规划: JEPA Policy, DUET-DINO, InstantMimic"]
    Hub --> P2["VLM 微动作接口与技能合成: Show-Harness, GTA-2"]
    Hub --> P3["物理接地 WM 与特种控制: Semigroup-JEPA, SwingBot, 单手双件装配, PccDiffuser, 水下四足"]
    Hub --> P4["Verifier 与可复现评测: No Free Checker"]
```

## 为什么重要

- 为VLM 控制与灵巧操作：11 篇论文阅读坐标研究与工程实践提供明确的方法基线、系统边界与可复现参考。
- 与知识库中相关控制、表征及评测体系交叉印证，便于横向比较优劣与适用前提。

## 核心机制

具身智能小站 2026-09-10 十一篇盘点阅读坐标：低延迟模仿、VLM 微动作、跨视角 latent 规划、物理泛化 WM、人形荡杠、单手装配、GPU RL、多 VLM 技能合成、连续体规划、verifier 综述、水下四足。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [JEPA Policy](../entities/paper-jepa-policy.md) · [Show-Harness](../entities/paper-show-harness.md)
- [模仿学习 (Imitation Learning)](../methods/imitation-learning.md)
- [Generative World Models](../methods/generative-world-models.md)
- [Manipulation](../tasks/manipulation.md)
- [开源可复现性 9 篇地图](./open-source-reproducibility-9-papers-technology-map.md)

## 参考来源

- [wechat_embodied_station_11_papers_vlm_manipulation_2026-09-10.md](../../sources/blogs/wechat_embodied_station_11_papers_vlm_manipulation_2026-09-10.md)

## 推荐继续阅读

- [模仿学习](../methods/imitation-learning.md)
- [Generative World Models](../methods/generative-world-models.md)
