---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2405.15223"
venue: "arXiv 2024"
code: https://github.com/thuml/iVideoGPT
summary: "Interactive VideoGPTs are scalable world models."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2405_15223_ivideogpt-interactive-videogpts-are-scal.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/repos/thuml-ivideogpt.md
  - ../../sources/papers/sa-2405-15223-ivideogpt-interactive-videogpts-are-scalable-wor_arxiv_2405_15223.md
original:
  - ../../sources/papers/sa-2405-15223-ivideogpt-interactive-videogpts-are-scalable-wor_arxiv_2405_15223.md
authors:
  - "Jialong Wu"
  - "Shaofeng Yin"
  - "Ningya Feng"
  - "Xu He"
  - "Dong Li"
  - "Jianye Hao"
  - "Mingsheng Long"
institutions: [tsinghua, huawei]
---

# iVideoGPT

**iVideoGPT: Interactive VideoGPTs are Scalable World Models** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 274/571** 篇，分组 **811 Foundation Embodied World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2405.15223v3 作者元数据](https://arxiv.org/abs/2405.15223v3)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2405.15223v3) 中明确匹配的已注册机构：Tsinghua University、Huawei。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Interactive VideoGPTs are scalable world models.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Interactive VideoGPTs are scalable world models.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  A["上下文帧 o1:T0"] --> B["条件 VQGAN 编码：上下文帧 N 个 token"]
  C["后续帧"] --> D["条件编码：以上下文为条件，仅 n 个 token (n≪N)"]
  B --> E["token 序列，帧间插入 slot token [S]"]
  D --> E
  F["动作：线性投影后加到 [S] 嵌入（微调时）"] --> E
  E --> G["自回归 Transformer iVideoGPT：逐 token 预测"]
  G --> H["预测后续帧 token → 解码器还原视频"]
  G --> I["奖励头：线性头接在观测末 token 隐状态（微调时）"]
  J["预训练：OXE + SSv2 无动作视频预测 (交叉熵)"] --> G
  H --> K["下游：用世界模型 rollout 扩充回放池，训练无模型 RL (DrQ-v2)"]
  I --> K
```

图依据：论文 §3.1 / §3.2 / §3.3 / Fig.3 / Fig.6

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 274/571 |
| 分组 | 811 Foundation Embodied World Models |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2405.15223> |
| 代码/项目 | <https://github.com/thuml/iVideoGPT> |

## 核心机制（归纳）

### 策展导读要点

Interactive VideoGPTs are scalable world models.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2405.15223) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **811 Foundation Embodied World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「iVideoGPT」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **811 Foundation Embodied World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 原文核对

表 1 的 BAIR 64×64 预测 FVD 由无动作条件的 75.0 降至有动作条件的 60.8。附录 A.3 的 PSNR、SSIM 与 LPIPS 取每个视频 100 次采样中的最佳结果，FVD 使用全部样本。VP2 滑门任务的接触细节仍受分辨率限制。

[2405.15223v3 PDF](https://arxiv.org/pdf/2405.15223v3) 的方法、表 1、预测与模型式控制实验。iVideoGPT 用上下文帧的高信息量编码和后续帧的紧凑编码降低 token 开销，再自回归生成后续视觉。表 1 的预测结果按三次运行统计。详见[原文归档](../../sources/papers/sa-2405-15223-ivideogpt-interactive-videogpts-are-scalable-wor_arxiv_2405_15223.md)。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as inference/predict.py
  participant D as npz_parser
  participant T as 压缩 tokenizer
  participant M as 视频预测模型
  U->>D: 读取数据集样本
  D->>U: 返回输入帧及可选动作
  U->>T: 编码上下文帧
  T->>M: 传入视觉和动作条件序列
  M->>T: 返回生成 token
  T->>U: 解码保存 rollout
```

公开入口从 NPZ 生成 rollout。动作条件和无动作权重拥有对应的输入约定。

> 核对依据（2026-12-08）：[`thuml/iVideoGPT@d601d5ca`](https://github.com/thuml/iVideoGPT/tree/d601d5cac9e96c6aa0c17cb37ed6a7c7ca1fb210) 的 [`inference/README.md`](https://github.com/thuml/iVideoGPT/blob/d601d5cac9e96c6aa0c17cb37ed6a7c7ca1fb210/inference/README.md)、[`inference/predict.py`](https://github.com/thuml/iVideoGPT/blob/d601d5cac9e96c6aa0c17cb37ed6a7c7ca1fb210/inference/predict.py)。

## 工程实践

比较动作条件、无动作预测及模型式策略时固定数据与观察帧数。视频质量指标对应特定评测集。

## 常见误区与局限

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [原文归档](../../sources/papers/sa-2405-15223-ivideogpt-interactive-videogpts-are-scalable-wor_arxiv_2405_15223.md)
- [官方实现及版本](../../sources/repos/thuml-ivideogpt.md)
- [`sources/papers/sun_awesome_wm_2405_15223_ivideogpt-interactive-videogpts-are-scal.md`](../../sources/papers/sun_awesome_wm_2405_15223_ivideogpt-interactive-videogpts-are-scal.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2405.15223>
- [arXiv PDF](https://arxiv.org/pdf/2405.15223)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3 方法（3.1–3.3）与 §4.3 模型强化学习设定（后者为略读）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2405.15223)
