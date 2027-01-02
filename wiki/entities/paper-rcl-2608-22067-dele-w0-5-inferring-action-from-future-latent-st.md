---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2608.22067"
summary: "In this paper, we propose DELE-w0.5, which infers robot actions from predicted future states without relying on video generation. Across 640 real-robot trials on four long-horizon manipulation tasks, our DELE-w0.5 achiev"
original: ../../sources/papers/rcl_awesome_wam_2608_22067_dele-w0-5-inferring-action-from-future-l.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2608_22067_dele-w0-5-inferring-action-from-future-l.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
authors:
  - "Fenghao Lei"
  - "Zhixiong Huang"
  - "Long Yang"
  - "Jiabao Chen"
  - "Peilin Huang"
  - "Han Fu"
  - "Zhuo Li"
  - "Xiaoxue Ren"
---

# DELE-w0.5

**DELE-w0.5: Inferring Action from Future Latent State for Robotic Manipulation** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 300/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2608.22067v4 作者元数据](https://arxiv.org/abs/2608.22067v4)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

In this paper, we propose DELE-w0.5, which infers robot actions from predicted future states without relying on video generation. Across 640 real-robot trials on four long-horizon manipulation tasks, our DELE-w0.5 achieves the best performance among all compared policies, attaining 62.5% overall full-task success an...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- In this paper, we propose DELE-w0.5, which infers robot actions from predicted future states without relying on video generation. Across 640 real-robot trials on four long-horizon manipulation tasks, our DELE-w0.5 achieves the best performance among all compared policies, attaining 62.5% overall full-task success an...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    L["语言指令 L"] --> TE["Text Encoder (Qwen3)"]
    O["当前多视角观测 O_t (3 个视角)"] --> VE["Vision Encoder (DINO-v3)"]
    TE --> PJ["线性投影到 1024 维 → l, z_t"]
    VE --> PJ
    PJ --> SS["Single-Stream Attention<br/>拼接 [l, z_t] 做自注意力"]
    SS --> CS["条件流：AdaLN(τ=1) 调制 → Q_c, K_c, V_c"]
    N1["带噪动作 chunk A_t^τ"] --> NS
    N2["带噪未来潜状态 z_(t+Δt)^τ<br/>由同一 Vision Encoder 编码 O_(t+Δt)，仅训练期"] --> NS["噪声流：AdaLN(τ~U[0,1]) 调制 → Q_n, K_n, V_n"]
    CS --> MA["拼接 Q,K,V 的 Masked Attention<br/>条件组双向；动作组看不到未来状态；未来状态组看全部"]
    NS --> MA
    MA --> OUT["投影头输出：动作 chunk Â_t（+ 训练期未来潜状态 ẑ_(t+Δt)）"]
    OUT --> LOSS["流匹配损失 L = L_a + λ·L_o"]
    OUT --> INF["推理：去掉未来状态 token，只生成动作序列，不生成视频"]
```

图依据：论文 §3.2–3.3、§4.1–4.4 / Fig.2、Fig.3

## 核心机制（归纳）

### 策展导读要点

In this paper, we propose DELE-w0.5, which infers robot actions from predicted future states without relying on video generation. Across 640 real-robot trials on four long-horizon manipulation tasks, our DELE-w0.5 achieves the best performance among all compared policies, attaining 62.5% overall full-task success an...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 300/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2608.22067> |
| 项目页 | <https://deepleap-x.com/research/dele-w0.5> |
| 子类 / 象限 | 潜空间预测与JEPA · 联合视频动作建模 · 高效推理与实时控制 · Q1 · One Model × 联合预测 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2608.22067) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「DELE-w0.5」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 常见误区与局限

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2608_22067_dele-w0-5-inferring-action-from-future-l.md`](../../sources/papers/rcl_awesome_wam_2608_22067_dele-w0-5-inferring-action-from-future-l.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2608.22067>
- [arXiv PDF](https://arxiv.org/pdf/2608.22067)：已通读方法部分（实验与附录以略读为准）：§1.2、§3、§4.1–4.4（含 Fig.1–3）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2608.22067)
