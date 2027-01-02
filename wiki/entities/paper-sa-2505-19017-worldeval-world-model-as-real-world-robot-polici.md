---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2505.19017"
venue: "arXiv 2025"
summary: "World model as real-world robot policy evaluator."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2505_19017_worldeval-world-model-as-real-world-robo.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/repos/liyaxuanliyaxuan-worldeval.md
original:
  - ../../sources/papers/sun_awesome_wm_2505_19017_worldeval-world-model-as-real-world-robo.md
authors:
  - "Yaxuan Li"
  - "Yichen Zhu"
  - "Junjie Wen"
  - "Chaomin Shen"
  - "Yi Xu"
institutions: [ecnu]
---

# WorldEval

**WorldEval: World Model as Real-World Robot Policies Evaluator** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 393/571** 篇，分组 **816 Policy Evaluation with World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2505.19017v1 作者元数据](https://arxiv.org/abs/2505.19017v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2505.19017v1) 中明确匹配的已注册机构：East China Normal University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

World model as real-world robot policy evaluator.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- World model as real-world robot policy evaluator.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  P["待评测策略：视觉编码器 + 语言编码器 + 动作解码器"] --> L["在动作解码器输出前提取 latent action embedding"]
  L --> J["投影层调维 → 乘可学习权重 α → 与语言嵌入相加"]
  F["初始帧 + 语言指令"] --> W["WAN 2.1 视频生成模型（DiT）<br/>LoRA 微调投影层与部分 DiT 线性层"]
  J --> W
  W --> G["生成该策略执行的机器人视频"]
  G --> S["Gemini-2.0 成功判定器：回答任务是否完成 yes/no"]
  S --> R["各策略世界模型成功率排序，对照真机排序相关性"]
```

图依据：论文 §3.2 Policy2Vec / §3.3 Automated Policy Verifier（Fig.2 框架总览，仅据正文描述）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 393/571 |
| 分组 | 816 Policy Evaluation with World Models |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2505.19017> |
| 项目页 | <https://worldeval.github.io> |

## 核心机制（归纳）

### 策展导读要点

World model as real-world robot policy evaluator.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2505.19017) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **816 Policy Evaluation with World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「WorldEval」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **816 Policy Evaluation with World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 实验调用者
  participant I as wanvideo infer.py
  participant A as 动作嵌入
  participant W as Wan 视频管线
  participant O as 输出目录
  U->>I: 传入元数据与可选动作条件
  I->>A: 按序列区间载入动作嵌入
  I->>W: 初始化管线并执行分块生成
  W->>I: 返回预测视频
  I->>O: 保存生成结果
```

图覆盖 WorldEval 发布的动作条件视频生成。评估结论应按论文的策略排序协议解读。

> 核对依据（2026-12-07）：[`liyaxuanliyaxuan/Worldeval@46084268`](https://github.com/liyaxuanliyaxuan/Worldeval/tree/46084268031412973a2b6eed425a51439cfa6e3e) 的 [`wanvideo/infer.py`](https://github.com/liyaxuanliyaxuan/Worldeval/blob/46084268031412973a2b6eed425a51439cfa6e3e/wanvideo/infer.py)。

## 常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 原文中的评测结果

原文 Table 1 的三项匹配任务中，WorldEval 的平均 MMRV 为 0.044，Pearson r 为 0.942。附录在不同背景下重复评估得 MMRV 0.047。排名证据只覆盖指定任务和策略，简单任务中的 FID 相关性不能直接推广到复杂任务。

## 工程实践

匹配模拟和实机初始场景，分别存档策略特征、生成设置与成功判决器，以真实排名校准代理评估。

## 局限

相关性依赖指定任务和策略。视频模拟与自动判决各有误差，需要独立真机回验。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [可核查的官方代码归档](../../sources/repos/liyaxuanliyaxuan-worldeval.md)

- [`sources/papers/sun_awesome_wm_2505_19017_worldeval-world-model-as-real-world-robo.md`](../../sources/papers/sun_awesome_wm_2505_19017_worldeval-world-model-as-real-world-robo.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2505.19017>
- [arXiv PDF](https://arxiv.org/pdf/2505.19017)：已通读方法部分（实验与附录以略读为准）：§1 Introduction、§3 Method（3.1–3.3）、§4 Experiments（4.2 起略读）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2505.19017)
