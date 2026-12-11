---
type: overview
tags: [world-models, category-hub, joint-architecture, diffusion, autoregressive, wam, shenlan-survey]
status: complete
updated: 2026-12-11
summary: "深蓝世界模型 15 项目 · 02 联合架构（6 篇）— 未来状态与动作在同一扩散/自回归骨干中联合建模，减少级联误差传递；代表 GR-1、UWM、WorldVLA、UVA。"
related:
  - ./world-models-15-open-source-technology-map.md
  - ./world-models-route-01-cascade.md
  - ./world-models-route-03-virtual-sandbox.md
  - ../concepts/world-action-models.md
  - ../methods/vla.md
  - ../entities/paper-shenlan-wm-07-worldvla.md
  - ../entities/paper-shenlan-wm-08-uwm.md
  - ../entities/paper-shenlan-wm-09-gr1.md
  - ../entities/paper-shenlan-wm-10-uva.md
  - ../entities/paper-shenlan-wm-11-cosmos-policy.md
  - ../entities/paper-shenlan-wm-12-f1-vla.md
sources:
  - ../../sources/blogs/wechat_shenlan_world_models_15_open_source_2026.md
  - ../../sources/papers/shenlan_world_models_15_reference_catalog.md
original:
  - ../../sources/papers/shenlan_wm_survey_07_worldvla.md
  - ../../sources/papers/shenlan_wm_survey_08_uwm.md
---

# 世界模型路线 02：联合架构

> **分类页**：**02 联合架构**；总地图见 [世界模型 15 项目技术地图](./world-models-15-open-source-technology-map.md)。

## 一句话定义

联合架构在共享 Transformer 或扩散骨干的同一次前向传播中联合建模未来视觉观测与动作输出，以减少级联误差传递。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| UWM | Unified World Models | 统一世界模型，联合建模观测与动作 |
| UVA | Unified Video Action Model | 统一视频-动作模型 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| WM | World Model | 学习环境动态以供想象/规划的世界模型 |
| MoE | Mixture-of-Experts | 门控网络加权组合多个专家子网络 |

## 为什么重要与核心问题

将未来观测预测与动作决策统一到单一骨干后，动作与未来场景之间能够形成双向交互，但同时显著抬高了训练复杂度、显存开销与高频控制下的实时性门槛。

## 核心原理

**能否让「想象未来」与「决定动作」在同一次前向传播中完成？** 联合架构用 **共享 Transformer/扩散骨干** 同时建模未来观测与动作——通过联合去噪、联合 token 预测或模态特定扩散时间步，减少级联架构的 **误差传递**。代价通常是 **训练与推理复杂度更高**，且需在 **实时性** 与 **生成质量** 间权衡（UVA 等工程化工作重点解决后者）。

**代表机制（策展）：** GPT 风格联合 token（GR-1）→ 模态特定扩散时间步（UWM）→ VLA+WM 双向增强（WorldVLA）→ 视频基础模型微调（Cosmos Policy）→ MoE 预见+控制（F1-VLA）

## 本组论文（6 篇）

| # | 工作 | Wiki 实体 | Source |
|---|------|-----------|--------|
| 07 | WorldVLA / RynnVLA-002 | [paper-shenlan-wm-07-worldvla.md](../entities/paper-shenlan-wm-07-worldvla.md) | [source](../../sources/papers/shenlan_wm_survey_07_worldvla.md) |
| 08 | UWM | [paper-shenlan-wm-08-uwm.md](../entities/paper-shenlan-wm-08-uwm.md) | [source](../../sources/papers/shenlan_wm_survey_08_uwm.md) |
| 09 | GR-1 | [paper-shenlan-wm-09-gr1.md](../entities/paper-shenlan-wm-09-gr1.md) | [source](../../sources/papers/shenlan_wm_survey_09_gr1.md) |
| 10 | UVA | [paper-shenlan-wm-10-uva.md](../entities/paper-shenlan-wm-10-uva.md) | [source](../../sources/papers/shenlan_wm_survey_10_uva.md) |
| 11 | Cosmos Policy | [paper-shenlan-wm-11-cosmos-policy.md](../entities/paper-shenlan-wm-11-cosmos-policy.md) | [source](../../sources/papers/shenlan_wm_survey_11_cosmos-policy.md) |
| 12 | F1-VLA | [paper-shenlan-wm-12-f1-vla.md](../entities/paper-shenlan-wm-12-f1-vla.md) | [source](../../sources/papers/shenlan_wm_survey_12_f1-vla.md) |

## 在 15 项目地图中的位置

| 字段 | 内容 |
|------|------|
| 分组 | 02 联合架构 |
| 篇数 | 6/15 |
| 概念对照 | [World Action Models](../concepts/world-action-models.md) — Joint 族文献坐标 |
| 姊妹路线 | [01 级联架构](./world-models-route-01-cascade.md)、[03 虚拟沙盒](./world-models-route-03-virtual-sandbox.md) |

## 架构与路线图

```mermaid
flowchart LR
    In["多模态输入: 观测 + 语言指令 + 状态"] --> Spine["共享 Transformer / 扩散骨干 (同一次前向联合建模)"]
    Spine --> OutObs["未来观测 / 视频预测"]
    Spine --> OutAct["连续 / 离散动作输出"]
    Spine --> M1["GPT 联合 Token: GR-1"]
    Spine --> M2["模态特定扩散时间步: UWM / 实时化工程: UVA"]
    Spine --> M3["VLA+WM 双向增强: WorldVLA (RynnVLA-002)"]
    Spine --> M4["视频基座微调与 MoE: Cosmos Policy, F1-VLA"]
```

## 工程实践与局限

- **工程实践**：在联合架构落地时需按模态分配扩散去噪时间步或使用异步推理/动作分块（参考 UVA 实时化工程与 [World Action Models](../concepts/world-action-models.md)）。
- **局限**：联合训练依赖同步的多模态动作–视频数据且推理延迟往往高于轻量纯动作头，部署前须对比纯动作基线确认未来预测分支的净收益。

## 关联页面

- [世界模型 15 项目技术地图](./world-models-15-open-source-technology-map.md)
- [World Action Models](../concepts/world-action-models.md)
- [VLA](../methods/vla.md)
- [机器人世界模型训练闭环 taxonomy](./robot-world-models-training-loop-taxonomy.md)

## 参考来源

- [wechat_shenlan_world_models_15_open_source_2026.md](../../sources/blogs/wechat_shenlan_world_models_15_open_source_2026.md) — <https://mp.weixin.qq.com/s/KZT8sI4n7GvHWyM20wN3gg>
- [shenlan_world_models_15_reference_catalog.md](../../sources/papers/shenlan_world_models_15_reference_catalog.md)

## 推荐继续阅读

- [GR-1（arXiv:2312.13139）](https://arxiv.org/abs/2312.13139) — 联合架构重要基线
- [UWM（arXiv:2504.02792）](https://arxiv.org/abs/2504.02792) — 模态特定扩散时间步
