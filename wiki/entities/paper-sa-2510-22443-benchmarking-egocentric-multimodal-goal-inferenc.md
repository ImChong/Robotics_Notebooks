---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-10-06
arxiv: "2510.22443"
venue: "NeurIPS 2025 Datasets and Benchmarks Track"
summary: "Goal inference benchmark dataset, containing 363 participants and 3,482 records, with human upper limit 93% accuracy and best VLM only 84%"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_2510_22443_benchmarking-egocentric-multimodal-goal.md
sources:
  - ../../sources/papers/sun_awesome_ego_2510_22443_benchmarking-egocentric-multimodal-goal.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# Benchmarking Egocentric Multimodal Goal Inference for Assistive Wearable Agents

**Benchmarking Egocentric Multimodal Goal Inference for Assistive Wearable Agents** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 171/249** 篇，分组 **Advanced Reasoning & Cutting-edge Advances**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Goal inference benchmark dataset, containing 363 participants and 3,482 records, with human upper limit 93% accuracy and best VLM only 84%

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- Goal inference benchmark dataset, containing 363 participants and 3,482 records, with human upper limit 93% accuracy and best VLM only 84%
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    SCR["§2.1 Script Generation：从热门 app 与常见环境出发，用 Llama 3.2 定稿脚本；每个脚本带 reference goal，并标注相关模态 V / A / D / L"]
    SCR --> AV["§2.2 Audiovisual Context：参与者用 Meta Aria 眼镜录制脚本；三名评审给出质量分、变量标注与 context window，达到一致性条件的录制被接受（约保留 80%）"]
    SCR --> DIG["§2.3 Digital Context：LLM 依全局状态（含 persona 与日期时间）与数字线索生成 Calendar、Messaging、Notes、Search、Videos、Maps、Music 七类 app 状态"]
    AV --> LONG["§2.4 Longitudinal Context：为每个样本构建 history bank（同一用户同一环境的 5 条往期观测，以 VLM 字幕 + 音频转写的 Socratic context 表示）"]
    AV --> DS["数据集：348 名参与者、3,477 条 (observation, goal) 对，含 vision / audio / digital / longitudinal 四种模态"]
    DIG --> DS
    LONG --> DS
    DS --> MCQ["§3.1 判别式评测：MCQ（1 个参考目标 + 3 个干扰项，分 similar / dissimilar 两套，由 sentenceBERT 余弦相似度分位区间贪心采样），共约 7k 题"]
    DS --> JUDGE["§3.2 生成式评测：模型开放式生成目标，LLM Judge 对照参考目标与脚本线索，给出 1.0 / 0.5 / 0 的相关性评分及理由"]
    MCQ --> MODELS["§4.1 评测对象：Llama、Qwen2.5-VL、InternVL-2.5 各尺寸及 GPT-4.1；音频先经说话人分离与 Whisper 转写"]
    JUDGE --> MODELS
    MODELS --> HUM["§4.2 人类基线：在高一致性子集上由人类对 MCQ 作答，作为模型性能上界的参照"]
    MODELS --> ABL["模态消融（SV / SVA / SVD / SVL 子集）：检验相关与无关模态的影响"]
```

图依据：数据集构建与评测协议流程图，论文 §2（Dataset，含 Fig. 2）、§3（Benchmark Tasks）、§4.1–§4.2；不含结果数字。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 171/249 |
| 分组 | Advanced Reasoning & Cutting-edge Advances |
| 出处 | NeurIPS 2025 Datasets and Benchmarks Track |
| 论文 | <https://arxiv.org/abs/2510.22443> |

## 核心机制（归纳）

### 策展导读要点

Goal inference benchmark dataset, containing 363 participants and 3,482 records, with human upper limit 93% accuracy and best VLM only 84%

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2510.22443) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **Advanced Reasoning & Cutting-edge Advances** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Benchmarking Egocentric Multimodal Goal Inference for Assistive Wearable Agents」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Advanced Reasoning & Cutting-edge Advances**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2510.22443 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2510_22443_benchmarking-egocentric-multimodal-goal.md`](../../sources/papers/sun_awesome_ego_2510_22443_benchmarking-egocentric-multimodal-goal.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2510.22443>
- [arXiv PDF](https://arxiv.org/pdf/2510.22443)：已通读摘要、§1、§2（Dataset 全部小节）、§3（Benchmark Tasks）、§4.1–§4.2 开头；§4.3 之后（LLM Judge 变体、模态消融结果）与附录略读或未读

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2510.22443)
