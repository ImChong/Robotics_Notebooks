---
type: entity
tags:
  - paper
  - vla
  - flow-matching
  - manipulation
  - data-efficiency
status: complete
updated: 2026-11-08
arxiv: "2609.26672"
related:
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ./paper-industrialvla-bench.md
  - ../overview/collab-wm-12-papers-technology-map.md
sources:
  - ../../sources/papers/varepsilon4p_arxiv_2609_26672.md
  - ../../sources/sites/varepsilon4p.md
  - ../../sources/blogs/wechat_embodied_station_12_papers_collab_wm_2026-09-23.md
summary: "ε4P（arXiv:2609.26672）：按 flow-matching 噪声阶段分工：低精度目标任务数据在高噪声保留语境，高精度异任务数据在低噪声传递动作精度。"
original:
  - ../../sources/papers/last500-20261212-rank-669.md
---

# ε4P（arXiv:2609.26672）

**ε4P**（*Imperfection for Precision: Upcycling Imperfect Data for High-Precision Robotic Manipulation*，[arXiv:2609.26672](https://arxiv.org/abs/2609.26672)，[项目页](https://varepsilon4p.github.io/)）来自 [具身智能小站 12 篇盘点](../../sources/blogs/wechat_embodied_station_12_papers_collab_wm_2026-09-23.md)。

## 一句话定义

**按 flow-matching 噪声阶段分工：低精度目标任务数据在高噪声保留语境，高精度异任务数据在低噪声传递动作精度。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ε4P | Imperfection for Precision | 本文 imperfect 数据升级框架 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| FM | Flow Matching | 连续流匹配生成/策略训练 |
| UMI | Universal Manipulation Interface | 常见异任务高精度示范来源 |

## 工程实践

只在一个机器人平台、小规模受控多相机数据上验证，跨本体与规模化复用还没有充分依据。

## 局限与风险

只在一个机器人平台、小规模受控多相机数据上验证，跨本体与规模化复用还没有充分依据。

## 为什么重要

- 亚毫米级精密操作常被昂贵任务专属遥操作数据卡住；ε4P 不粗暴混合 imperfect 源，而用 flow time 作 admission filter。
- 开源结论：**未开源**（步骤 2.5，2026-09-23）。
- 与 [12 篇技术地图](../overview/collab-wm-12-papers-technology-map.md) 中同类工作可横向对照。

## 流程总览

```mermaid
flowchart TD
    A["三类数据源<br/>Dpt 目标任务高精度 / Dpm 目标任务低精度 / Dtm 异任务高精度"] --> B["离线估计准入边界（只算一次，训练中固定）"]
    B --> C["Dpm 边界 tpm：训练 flow-time 条件的源分类器<br/>区分 xt 来自 Dpm 还是 Dpt"]
    C --> D["tpm = AUC 与 0.5 偏差 ≤ σ 的最早 flow time<br/>Tpm = [tpm, 1]"]
    B --> E["Dtm 边界 ttm：在 π0.5 上测 action 依赖 dact(t) 与 context 依赖 dctx(t)"]
    E --> F["ttm = dact ≥ dctx 的最晚 flow time<br/>Ttm = [0, ttm]"]
    G["Dpt：Tpt = [0, 1]"] --> H
    D --> H["训练：按源采样 s ~ π，再从 Ts 均匀采样 t"]
    F --> H
    H --> I["xt = tε + (1−t)a，标准 flow-matching 目标优化<br/>（π、模型结构、目标不变）"]
```

图依据：论文 §III-A/B/C/D（Eq. 1、5–8，Fig. 2–3）

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.26672](https://arxiv.org/abs/2609.26672) |
| **开源** | **未开源** |
| **要点** | 离线估计 t_pm / t_tm 边界；训练时按源采样可接受 flow time；策略架构与目标不变。 |
| **文内指标** | ATX 插入 80.0%、两阶段线缆 88.3%、螺栓分拣 91.7%；相对 native co-training 最高 +31.7 pp。 |

## 源码运行时序图

**不适用**（入库日模型/训练权重未公开，或仅有 API/CLI 封装；无可运行官方训练/推理入口。）

## 实验与评测

- ATX 插入 80.0%、两阶段线缆 88.3%、螺栓分拣 91.7%；相对 native co-training 最高 +31.7 pp。
- **读法：** 索引级摘要；逐项对照与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [12 篇技术地图](../overview/collab-wm-12-papers-technology-map.md)；与同 arXiv 节点不重复造页。

## 结论

**ε4P 证明 imperfect 数据的价值在「何时贡献」而非「是否保留」；项目页入库日无 GitHub。**

1. 开源边界：**未开源** — 以项目页实际链接为准（入库日 2026-09-23）。
2. 核心机制：离线估计 t_pm / t_tm 边界；训练时按源采样可接受 flow time；策略架构与目标不变。…
3. 部署前核对任务协议与硬件条件，勿直接横比公众号摘录数字。

## 关联页面

- [vla](../methods/vla.md)
- [imitation-learning](../methods/imitation-learning.md)
- [manipulation](../tasks/manipulation.md)
- [paper-industrialvla-bench](./paper-industrialvla-bench.md)

## 参考来源

- [varepsilon4p_arxiv_2609_26672.md](../../sources/papers/varepsilon4p_arxiv_2609_26672.md)
- [wechat_embodied_station_12_papers_collab_wm_2026-09-23.md](../../sources/blogs/wechat_embodied_station_12_papers_collab_wm_2026-09-23.md)
- [arXiv:2609.26672](https://arxiv.org/abs/2609.26672)
- [arXiv PDF](https://arxiv.org/pdf/2609.26672)：已通读方法部分（实验与附录以略读为准）：§III Approach（A–D）

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.26672)
- [项目页](https://varepsilon4p.github.io/)



## 一手证据核对：表 V、局限及附录；全文 v1

ε4P 对不同来源的非完美示范分配不同纳入区域，同时用真机对比替换目标任务数据后的表现。

只在一个机器人平台、小规模受控多相机数据上验证，跨本体与规模化复用还没有充分依据。

- [原文核对归档](../../sources/papers/last500-20261212-rank-669.md)。
