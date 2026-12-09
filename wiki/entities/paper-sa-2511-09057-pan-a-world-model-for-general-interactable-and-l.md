---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-12-09
arxiv: "2511.09057"
venue: "arXiv 2025"
summary: "General, interactable, and long-horizon world simulation model."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2511_09057_pan-a-world-model-for-general-interactab.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/papers/sa-2511-09057-pan-a-world-model-for-general-interactable-and-l_arxiv_2511_09057.md
  - ../../sources/sites/sa-2511-09057-pan-a-world-model-for-general-interactable-and-l-project.md
original:
  - ../../sources/papers/sa-2511-09057-pan-a-world-model-for-general-interactable-and-l_arxiv_2511_09057.md
---

# PAN

**PAN: A World Model for General, Interactable, and Long-Horizon World Simulation** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 149/571** 篇，分组 **47 General Foundation World Models**。

## 一句话定义

General, interactable, and long-horizon world simulation model.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- General, interactable, and long-horizon world simulation model.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    OBS["观测 o_t（视频）"] --> ENC["Vision Encoder h<br/>Qwen2.5-VL-7B 视觉塔 → 潜表示 ŝ_t"]
    ENC --> BB
    ACT["自然语言动作 a_t<br/>（视频块级）"] --> BB
    HIST["历史 (ŝ_1, a_1, …, ŝ_t, a_t)<br/>多轮对话格式，窗口内最近 10 轮"] --> BB
    BB["自回归世界模型骨干 f<br/>Qwen2.5-VL-7B 语言模型 + 256 个可学习 query<br/>→ 下一潜世界状态 ŝ_t+1（256 个连续 token）"]
    BB --> DEC
    ACT --> T5["umT5 编码动作文本"] --> DEC
    PREV["上一块的部分去噪上下文 ô_t"] --> DEC
    DEC["视频扩散解码器 g<br/>Wan2.1-T2V-14B 改造，Causal Swin-DPM<br/>滑窗内两块不同噪声级，块级因果注意力<br/>潜状态经新增 cross-attention 流（零初始化）注入"]
    DEC --> NEXT["预测下一段视频 ô_t+1"]
    NEXT -.->|"自回归 rollout：作为下一步观测上下文"| ENC
    subgraph TR["训练（两阶段）"]
        S1["阶段 1 模块级：冻结 VLM（视觉编码器+骨干），<br/>把解码器适配为 Causal Swin-DPM"] --> S2["阶段 2 联合训练：GLP 生成式目标 (flow matching)<br/>VLM 冻结，只训 query 嵌入与解码器"]
    end
```

图依据：论文 §2.1–2.3 / Fig. 1 与补充材料 §1（模型架构）、§2（训练）；rollout 回灌箭头依据式 (4)–(6)。树状规划（Fig. 3）与 WR-Arena 评测未在图中展开。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 149/571 |
| 分组 | 47 General Foundation World Models |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2511.09057> |
| 项目页 | <https://panworld.ai/> |

## 核心机制（归纳）

PAN 用 Qwen2.5-VL 维护动作条件的潜状态，通过 Wan2.1 解码观测，并重新编码生成片段供下一轮使用。

## 评测与指标

Qwen2.5-VL 生成 256 个世界状态词元，Wan2.1 解码器用两个相差半程噪声的块维持连续性。表 S2 从 Wan2.1 到 PAN 无 VLM 再到完整 PAN，转场平滑为 11.0→44.6→53.6，仿真一致性为 36.2→60.9→64.1。图 S3 的完整 PAN 从第 1 轮 87.0 降到第 9 轮 69.9。

## 与其他工作对比

同分组的项目索引见[技术地图](../overview/sun-awesome-wm-technology-map.md)。对照实验时保留各原文的任务、输入和评分口径。

## 结论

补充表 S2 的最大平滑度增益出现在引入错位噪声滑窗后。

- 把跨片段平滑与多轮一致性分别计分。
- 用 WR-Arena 的动作、长时预测和规划三套协议对照。
- 按论文版本区分 PAN 与 PAN 2 的源码和模型。

## 原文核对

通读第 1–5 节、扩展数据图 1–3 和补充第 1–7 节，含去噪窗口、数据过滤、评测与消融。

[论文 PDF](https://arxiv.org/pdf/2511.09057v4) · [原文归档](../../sources/papers/sa-2511-09057-pan-a-world-model-for-general-interactable-and-l_arxiv_2511_09057.md)

## 源码运行时序图

**待核对**。项目域名当前发布 PAN 2 的代码与推理资料，尚未证实这些入口可运行 2511.09057 的 PAN 原版。

> 核对依据（2026-12-09）：<https://panworld.ai/>、<https://github.com/ifm-ai/PAN2>、<https://arxiv.org/abs/2511.09057v4>。

## 工程实践

保留语言动作、低层控制及 VLM 评审三种边界。附录训练只看最近 10 轮，推理回灌生成观测，需检查漂移曲线。当前官网的 PAN 2 使用后续版本入口。

## 常见误区与局限

自然语言以视频块为单位指定高层动作，表达连续力矩与本体反馈的精度有限。多轮滚动仍可能出现物体漂移。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [原文归档](../../sources/papers/sa-2511-09057-pan-a-world-model-for-general-interactable-and-l_arxiv_2511_09057.md)
- [官方项目页核对](../../sources/sites/sa-2511-09057-pan-a-world-model-for-general-interactable-and-l-project.md)
- [`sources/papers/sun_awesome_wm_2511_09057_pan-a-world-model-for-general-interactab.md`](../../sources/papers/sun_awesome_wm_2511_09057_pan-a-world-model-for-general-interactab.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2511.09057>
- [arXiv PDF](https://arxiv.org/pdf/2511.09057)：已通读方法部分（实验与附录以略读为准）：§2 GLP 框架与设计选择、§5.3 训练、补充材料 §1 模型架构与 §2 训练（评测与其余附录略读）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2511.09057)
