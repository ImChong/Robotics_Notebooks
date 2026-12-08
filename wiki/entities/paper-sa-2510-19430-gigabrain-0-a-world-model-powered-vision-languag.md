---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-12-07
arxiv: "2510.19430"
venue: "arXiv 2025"
summary: "World model-powered VLA."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2510_19430_gigabrain-0-a-world-model-powered-vision.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/repos/paper_sa_2510_19430_gigabrain_0_a_world_model_powered_vision_languag.md
  - ../../sources/repos/giga-brain-0.md
original:
  - ../../sources/papers/sun_awesome_wm_2510_19430_gigabrain-0-a-world-model-powered-vision.md
---

# GigaBrain-0

**GigaBrain-0: A World Model-Powered Vision-Language-Action Model** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 221/571** 篇，分组 **63 World Models for VLA Training & Evaluation Combining Paradigms**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

World model-powered VLA.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- World model-powered VLA.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph DATA["训练数据来源（§4）"]
        D1["真实机器人数据<br/>公开数据集 + 自采数据"]
        D2["GigaWorld 生成数据<br/>Real2Real / View / Sim2Real / Human Video Transfer<br/>Video Generation + Inverse Dynamics / Multiview Video"]
    end
    D1 --> M
    D2 --> M
    subgraph M["GigaBrain-0 模型（§3，Mixture-of-Transformers）"]
        I["输入：RGB-D（SigLIP，深度通道零初始化扩展）<br/>+ 语言指令 + 机器人 State"]
        VL["Vision-Language Expert<br/>PaliGemma2 VLM"]
        COT["Embodied CoT 中间表示<br/>10 个 Trajectory Token → GRU 解码 2D 轨迹关键点<br/>Subgoal Language（自回归）<br/>Discrete Action Token（自回归）"]
        AE["Action Expert：Action DiT + Flow Matching<br/>输入噪声动作块"]
        OUT["输出：连续 Action Chunk"]
        I --> VL --> COT
        VL --> AE
        COT -.->|"Knowledge Insulation 隔离梯度干扰"| AE
        AE --> OUT
    end
```

图依据：论文 §3 / Fig.2（模型）、§4（数据来源）；COT→Action Expert 的虚线表示 Knowledge Insulation 仅隔离梯度，非数据流

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 221/571 |
| 分组 | 63 World Models for VLA Training & Evaluation Combining Paradigms |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2510.19430> |
| 项目页 | <https://gigabrain0.github.io/> |

## 核心机制（归纳）

### 策展导读要点

World model-powered VLA.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2510.19430) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **63 World Models for VLA Training & Evaluation Combining Paradigms** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「GigaBrain-0」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **63 World Models for VLA Training & Evaluation Combining Paradigms**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 训练调用者
  participant T as scripts/train.py
  participant E as 环境准备
  participant G as giga_train
  U->>T: 传入配置
  T->>E: 解析依赖并配置环境
  T->>G: 调用 launch_from_config
  G->>T: 返回训练任务结果
```

图覆盖 GigaBrain-0 公开训练包装器。运行依赖配置中指定的模型、数据及训练组件。

> 核对依据（2026-12-07）：[`open-gigaai/giga-brain-0@5f450a9d`](https://github.com/open-gigaai/giga-brain-0/tree/5f450a9d3368876ddb6e4b5bd7134afba1801fb9) 的 [`scripts/train.py`](https://github.com/open-gigaai/giga-brain-0/blob/5f450a9d3368876ddb6e4b5bd7134afba1801fb9/scripts/train.py)。

## 常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

### 原文核对

Jetson AGX Orin 上 Small 402M 与 π0 3.2B 在同一 G1 清桌测试均为 80%，前者 0.13 秒、1.9 GB，后者 1.28 秒、17.5 GB。泛化实验分别改变服装外观、摆放或视点。

上述时延专属 Small 与该硬件。正文给出五类生成数据思路，但把完整世界模型训练配置留给 GigaWorld 的独立报告。

## 工程实践

准备训练包装器的外部依赖与数据配置。用同一任务拆分比较视频建模和 VLA 动作结果。

## 局限

多来源数据的增益取决于数据覆盖和动作接口。扩展到新硬件时需单独检查控制频率。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [可核查的官方代码归档](../../sources/repos/giga-brain-0.md)

- [GigaBrain-0 源码归档](../../sources/repos/paper_sa_2510_19430_gigabrain_0_a_world_model_powered_vision_languag.md)（<https://github.com/open-gigaai/giga-brain-0>）

- [`sources/papers/sun_awesome_wm_2510_19430_gigabrain-0-a-world-model-powered-vision.md`](../../sources/papers/sun_awesome_wm_2510_19430_gigabrain-0-a-world-model-powered-vision.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2510.19430>
- [arXiv PDF](https://arxiv.org/pdf/2510.19430)：已通读方法部分（实验与附录以略读为准）：§3 GigaBrain-0 Model、§4 GigaBrain-0 Data（§4.1–4.2）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2510.19430)
