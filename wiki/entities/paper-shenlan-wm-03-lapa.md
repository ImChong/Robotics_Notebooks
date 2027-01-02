---
type: entity
tags: [paper, world-models, shenlan-survey, open-source, ai2, kaist, microsoft, nvidia, uw]
status: complete
updated: 2027-01-02
arxiv: "2410.11758"
venue: "ICLR 2025"
summary: "无动作标签互联网视频学离散潜在动作，少量机器人微调超越完整标签 SOTA VLA。"
original: ../../sources/papers/shenlan_wm_survey_03_lapa.md
sources:
  - ../../sources/papers/shenlan_wm_survey_03_lapa.md
  - ../../sources/papers/shenlan_world_models_15_reference_catalog.md
  - ../../sources/blogs/wechat_shenlan_world_models_15_open_source_2026.md
related:
  - ../overview/world-models-15-open-source-technology-map.md
  - ../overview/world-models-route-01-cascade.md
  - ../overview/robot-world-models-training-loop-taxonomy.md
  - ../methods/generative-world-models.md
  - ../concepts/world-action-models.md
authors:
  - "Seonghyeon Ye"
  - "Joel Jang"
  - "Byeongguk Jeon"
  - "Sejune Joo"
  - "Jianwei Yang"
  - "Baolin Peng"
  - "Ajay Mandlekar"
  - "Reuben Tan"
  - "Yu-Wei Chao"
  - "Bill Yuchen Lin"
  - "Lars Liden"
  - "Kimin Lee"
  - "Jianfeng Gao"
  - "Luke Zettlemoyer"
  - "Dieter Fox"
  - "Minjoon Seo"
---

# LaPA

**LaPA: Latent Action Pretraining from Videos** 收录于 [深蓝具身智能 · 世界模型 15 开源项目专题](https://mp.weixin.qq.com/s/KZT8sI4n7GvHWyM20wN3gg) **第 03/15** 篇，归类为 **01 级联架构**。

> 署名核对（2027-01-02）：[arXiv:2410.11758v2 作者元数据](https://arxiv.org/abs/2410.11758v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

无动作标签互联网视频学离散潜在动作，少量机器人微调超越完整标签 SOTA VLA。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SOTA | State of the Art | 当前最优水平 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |

## 为什么重要

- 无动作标签互联网视频学离散潜在动作，少量机器人微调超越完整标签 SOTA VLA。
- 属于 [世界模型 15 项目地图](../overview/world-models-15-open-source-technology-map.md) **路线 01**。

## 流程总览

```mermaid
flowchart TD
  A["无动作标注视频 + 语言指令"] --> B["1. Latent Action Quantization（VQ-VAE 目标，NSVQ）<br/>编码器输入当前帧 x_t 与未来帧 x_t+H → 离散潜动作 z_t<br/>解码器用 z_t 与 x_t 重建 x_t+H"]
  B --> C["用编码器作逆动力学模型，给所有帧标注潜动作 z_t"]
  C --> D["2. Latent Pretraining<br/>预训练 VLM 根据指令与当前图像预测 z_t（行为克隆形式）<br/>接单层 MLP 潜动作头，冻结视觉编码器"]
  D --> E["3. Action Finetuning<br/>少量带真实动作（末端 delta）的轨迹<br/>丢弃潜动作头，换新动作头"]
  E --> F["可在真机执行的 LAPA 策略"]
```

图依据：论文 §3.1–3.3 / Fig. 2。

## 核心机制（归纳）

### 1）策展导读要点

先预测未来视觉/潜特征（视频、RGB-D、法线等），再由独立或轻量动作头解码控制指令；误差在级联各段传递，工程上易拆模块复用。

### 2）策展导读要点

无动作标签互联网视频学离散潜在动作，少量机器人微调超越完整标签 SOTA VLA。

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

### 源码运行时序图

**不适用**：已核对 arXiv:2410.11758 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 03/15 |
| 路线 | 01 级联架构 |
| 出处 | ICLR 2025 |
| 文内引用 | 252（2026-06-02，策展） |
| arXiv | [2410.11758](https://arxiv.org/abs/2410.11758) |

## 结论

**LaPA 的关键取舍是「用离散潜在动作换掉动作标签」：把无标签互联网视频变成可用的预训练语料，机器人数据只承担少量微调，就能超过依赖完整标签的 SOTA VLA。**

- 真正起作用的机制是潜在动作这层中介——先从无动作标签视频学离散潜在动作，再用少量机器人数据对齐真实控制，数据瓶颈从「标注」移到「视频规模」。
- 架构上属 **01 级联**：先预测未来视觉/潜特征，再由独立或轻量动作头解码控制指令；好处是模块易拆易复用，代价是误差会沿级联各段传递。
- 使用边界：本页为清单索引，ICLR 2025 的量化增益以原文为准；开源 WM 项目的引用量与控制一致性/下游增益无简单线性关系，复现前需核对 License 与权重。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作对比

- 与 [world-models-15-open-source-technology-map](../overview/world-models-15-open-source-technology-map.md)、[world-models-route-01-cascade](../overview/world-models-route-01-cascade.md)、[robot-world-models-training-loop-taxonomy](../overview/robot-world-models-training-loop-taxonomy.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 开源 WM 项目的引用量与 **控制一致性/下游任务增益** 无简单线性关系；复现前需核对 License 与权重。

## 关联页面

- 路线 hub：[world-models-route-01-cascade.md](../overview/world-models-route-01-cascade.md)
- 总地图：[world-models-15-open-source-technology-map.md](../overview/world-models-15-open-source-technology-map.md)
- 原始 source：[shenlan_wm_survey_03_lapa.md](../../sources/papers/shenlan_wm_survey_03_lapa.md)

## 关联页面

- [行为克隆](../methods/behavior-cloning.md)：用于理解示范监督训练。
- [视觉–语言–动作模型](../methods/vla.md)：用于理解视觉和语言条件化动作。

## 参考来源

- [shenlan_wm_survey_03_lapa.md](../../sources/papers/shenlan_wm_survey_03_lapa.md)
- [shenlan_world_models_15_reference_catalog.md](../../sources/papers/shenlan_world_models_15_reference_catalog.md)
- [wechat_shenlan_world_models_15_open_source_2026.md](../../sources/blogs/wechat_shenlan_world_models_15_open_source_2026.md)
- [arXiv PDF](https://arxiv.org/pdf/2410.11758)：已通读方法部分（实验与附录以略读为准）：§3 LAPA（3.1 Latent Action Quantization、3.2 Latent Pretraining、3.3 Action Finetuning）、Fig. 2

## 推荐继续阅读

- [arXiv:2410.11758](https://arxiv.org/abs/2410.11758) — 论文全文
- [深蓝具身智能原文](https://mp.weixin.qq.com/s/KZT8sI4n7GvHWyM20wN3gg)
