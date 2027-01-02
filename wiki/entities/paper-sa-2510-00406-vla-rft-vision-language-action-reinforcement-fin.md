---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2510.00406"
venue: "arXiv 2025"
summary: "VLA reinforcement fine-tuning with verified rewards in world simulators."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2510_00406_vla-rft-vision-language-action-reinforce.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original:
  - ../../sources/papers/sun_awesome_wm_2510_00406_vla-rft-vision-language-action-reinforce.md
authors:
  - "Hengtao Li"
  - "Pengxiang Ding"
  - "Runze Suo"
  - "Yihao Wang"
  - "Zirui Ge"
  - "Dongyuan Zang"
  - "Kexian Yu"
  - "Mingyang Sun"
  - "Hongyin Zhang"
  - "Donglin Wang"
  - "Weihua Su"
institutions: [zju, westlake, fudan]
---

# VLA-RFT

**VLA-RFT: Vision-Language-Action Reinforcement Fine-tuning with Verified Rewards in World Simulators** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 228/571** 篇，分组 **63 World Models for VLA Training & Evaluation Combining Paradigms**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2510.00406v1 作者元数据](https://arxiv.org/abs/2510.00406v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2510.00406v1) 中明确匹配的已注册机构：Zhejiang University、Westlake University、Fudan University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

VLA reinforcement fine-tuning with verified rewards in world simulators.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- VLA reinforcement fine-tuning with verified rewards in world simulators.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  subgraph S1["Stage I 预训练"]
    D["离线数据集 D"] --> WMT["世界模型（tokenizer + 自回归 Transformer）：最大似然训练"]
    D --> VLAT["VLA：VLM 编码器 + flow-matching 动作头，MSE flow 损失预训练"]
  end
  subgraph S2["Stage II 世界模型中的强化微调"]
    IN["初始帧 o_i + 语言指令 l_i + 机器人状态 s_i"] --> SDE["SDE-Policy：Sigma Net 给出方差，K=10 步高斯采样得动作块"]
    SDE --> ROLL["N 条 rollout 的动作块"]
    ROLL --> WMS["世界模型自回归生成未来帧轨迹"]
    WMS --> RW["verified reward：与真值帧的 L1 + LPIPS 之负加权和"]
    RW --> ADV["组内基线：Adv_n = R_n - 组平均 R"]
    ADV --> GRPO["GRPO 更新策略与 Sigma Net（含辅助 flow MSE 与熵项）"]
    GRPO -.下一轮.-> SDE
  end
  WMT --> WMS
  VLAT --> SDE
```

图依据：论文 §3 / Fig.2、Algorithm 1

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 228/571 |
| 分组 | 63 World Models for VLA Training & Evaluation Combining Paradigms |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2510.00406> |

## 核心机制（归纳）

### 策展导读要点

VLA reinforcement fine-tuning with verified rewards in world simulators.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2510.00406) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **63 World Models for VLA Training & Evaluation Combining Paradigms** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「VLA-RFT」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **63 World Models for VLA Training & Evaluation Combining Paradigms**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

**待核对**。当前可核查 VLA-RFT 论文流程，尚未定位与文中仿真打分一致的公开训练入口。

> 核对依据（2026-12-07）：<https://arxiv.org/abs/2510.00406>。

## 常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

### 原文核对

以 Tables 2 和 4 为准，LIBERO 标准平均为 86.6%→91.1%，提升 4.5 个百分点。仅动作距离奖励和生成帧对实拍帧的奖励分别为 87.7% 与 87.1%。

§4.3 正文的 91.3% 与表不一致，按表记录。奖励仍衡量与离线示范的相似性，结果来自 LIBERO，未建立真机或超越专家的证据。

## 工程实践

锁定世界模型、奖励和 rollout 长度。策略优化效果需要用独立环境的同一协议复测。

## 局限

打分基于模型生成的状态，生成误差可能导致不可靠的高分动作。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2510_00406_vla-rft-vision-language-action-reinforce.md`](../../sources/papers/sun_awesome_wm_2510_00406_vla-rft-vision-language-action-reinforce.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2510.00406>
- [arXiv PDF](https://arxiv.org/pdf/2510.00406)：已通读方法部分（实验与附录以略读为准）：§3 方法、§4 实验

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2510.00406)
