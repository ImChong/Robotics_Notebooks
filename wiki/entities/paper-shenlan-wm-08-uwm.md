---
type: entity
tags: [paper, world-models, shenlan-survey, open-source, toyota-research, uw]
status: complete
updated: 2026-12-10
arxiv: "2504.02792"
venue: "RSS 2025"
summary: "视频与动作扩散统一 Transformer，模态特定扩散时间步表策略/动力学/生成器。"
original: ../../sources/papers/shenlan_wm_survey_08_uwm.md
sources:
  - ../../sources/papers/shenlan_wm_survey_08_uwm.md
  - ../../sources/papers/shenlan_world_models_15_reference_catalog.md
  - ../../sources/blogs/wechat_shenlan_world_models_15_open_source_2026.md
related:
  - ../overview/world-models-15-open-source-technology-map.md
  - ../overview/world-models-route-02-joint.md
  - ../overview/robot-world-models-training-loop-taxonomy.md
  - ../methods/generative-world-models.md
  - ../concepts/world-action-models.md
---

# Unified World Models (UWM)

**Unified World Models (UWM)** 收录于 [深蓝具身智能 · 世界模型 15 开源项目专题](https://mp.weixin.qq.com/s/KZT8sI4n7GvHWyM20wN3gg) **第 08/15** 篇，归类为 **02 联合架构**。

## 一句话定义

视频与动作扩散统一 Transformer，模态特定扩散时间步表策略/动力学/生成器。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| UWM | Unified World Models | 统一世界模型，联合建模观测与动作 |

## 为什么重要

- 视频与动作扩散统一 Transformer，模态特定扩散时间步表策略/动力学/生成器。
- 属于 [世界模型 15 项目地图](../overview/world-models-15-open-source-technology-map.md) **路线 02**。

## 流程总览

```mermaid
flowchart TD
  A["当前观测 o：ResNet-18 编码各相机帧<br/>+ 两个扩散时间步嵌入 → AdaLN 条件"] --> T
  B["带噪动作 a(ta) → MLP 动作嵌入"] --> T
  C["带噪下一观测 o′(to′)：冻结 SDXL VAE 潜空间 → patchify"] --> T
  T["扩散 Transformer（含 register token）<br/>预测 ε_a 与 ε_o′"]
  T --> L["训练：独立采样 ta、to′，去噪损失 w_a·‖ε_a‖ + w_o′·‖ε_o′‖"]
  V["无动作视频数据：固定 ta = T，动作用随机噪声代替"] --> L
  T --> Q{"推理：设定 ta、to′"}
  Q -- "to′ = T" --> P["策略 p(a|o)"]
  Q -- "ta = T" --> VP["视频预测 p(o′|o)"]
  Q -- "ta = 0" --> FD["前向动力学 p(o′|o, a)"]
  Q -- "to′ = 0" --> ID["逆动力学 p(a|o, o′)"]
```

图依据：论文 §III-B 至 §III-D / Fig. 2、Fig. 3、式 (1)–(5)。

## 核心机制（归纳）

### 1）策展导读要点

未来观测与动作在同一扩散/自回归骨干中联合建模，减少级联误差累积；适合端到端 VLA/操控闭环。

### 2）策展导读要点

视频与动作扩散统一 Transformer，模态特定扩散时间步表策略/动力学/生成器。

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

### 源码运行时序图

**不适用**：已核对 arXiv:2504.02792 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 08/15 |
| 路线 | 02 联合架构 |
| 出处 | RSS 2025 |
| 文内引用 | 102（2026-06-02，策展） |
| arXiv | [2504.02792](https://arxiv.org/abs/2504.02792) |

## 结论

**UWM 的取舍是把视频与动作塞进同一个扩散 Transformer，再用「模态特定扩散时间步」这一个旋钮，让同一模型分别当策略、动力学模型或视频生成器。**

- 真正起作用的是联合建模而非多头拼接：未来观测与动作在同一骨干中一起去噪，因而不像级联架构那样逐段累积误差，适合端到端 VLA / 操控闭环。
- 代价在于耦合——模型必须同时把视频生成与动作预测学好，不再能像级联路线那样单独替换或复用某一段模块。
- 使用边界：本页为清单索引（RSS 2025，[路线 02 联合架构](../overview/world-models-route-02-joint.md)），量化 benchmark 与实机指标以原文为准；引用量不代表下游增益，复现前需核对 License 与权重。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作对比

- 与 [world-models-15-open-source-technology-map](../overview/world-models-15-open-source-technology-map.md)、[world-models-route-02-joint](../overview/world-models-route-02-joint.md)、[robot-world-models-training-loop-taxonomy](../overview/robot-world-models-training-loop-taxonomy.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 开源 WM 项目的引用量与 **控制一致性/下游任务增益** 无简单线性关系；复现前需核对 License 与权重。

## 关联页面

- 路线 hub：[world-models-route-02-joint.md](../overview/world-models-route-02-joint.md)
- 总地图：[world-models-15-open-source-technology-map.md](../overview/world-models-15-open-source-technology-map.md)
- 原始 source：[shenlan_wm_survey_08_uwm.md](../../sources/papers/shenlan_wm_survey_08_uwm.md)

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)：了解世界预测与动作生成。
- [视频生成与编辑](../methods/video-generation-workflow.md)：对照生成条件与时间一致性。

## 参考来源

- [shenlan_wm_survey_08_uwm.md](../../sources/papers/shenlan_wm_survey_08_uwm.md)
- [shenlan_world_models_15_reference_catalog.md](../../sources/papers/shenlan_world_models_15_reference_catalog.md)
- [wechat_shenlan_world_models_15_open_source_2026.md](../../sources/blogs/wechat_shenlan_world_models_15_open_source_2026.md)
- [arXiv PDF](https://arxiv.org/pdf/2504.02792)：已通读方法部分（实验与附录以略读为准）：§III Method（A 问题设定、B 耦合视频-动作扩散、C 架构、D 训练范式）、Fig. 2 / 3

## 推荐继续阅读

- [arXiv:2504.02792](https://arxiv.org/abs/2504.02792) — 论文全文
- [深蓝具身智能原文](https://mp.weixin.qq.com/s/KZT8sI4n7GvHWyM20wN3gg)
