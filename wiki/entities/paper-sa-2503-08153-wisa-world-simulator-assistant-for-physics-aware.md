---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2503.08153"
venue: "arXiv 2025"
code: https://github.com/360CVGroup/WISA
summary: "World simulator assistant for physics-aware text-to-video generation."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2503_08153_wisa-world-simulator-assistant-for-physi.md
sources:
  - ../../sources/papers/sun_awesome_wm_2503_08153_wisa-world-simulator-assistant-for-physi.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# WISA

**WISA: World Simulator Assistant for Physics-Aware Text-to-Video Generation** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 168/571** 篇，分组 **51 General Interactive Frameworks**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

World simulator assistant for physics-aware text-to-video generation.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- World simulator assistant for physics-aware text-to-video generation.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TB
  subgraph data["WISA-32K 数据构建（Fig. 3）"]
    A["定义 17 种物理现象并人工收集 32000 段视频"] --> B["镜头检测与美学评分过滤"]
    B --> C["Qwen2-VL 生成视频描述"]
    C --> D["GPT-4o mini 基于描述标注物理信息"]
    D --> E["文本物理描述"]
    D --> F["定性物理类别（29 类）"]
    D --> G["定量物理属性：密度 / 时间 / 温度"]
  end
  subgraph model["WISA 注入 CogVideoX（Fig. 4）"]
    E -->|"与视频描述拼接"| H["T5 文本编码 + MM-DiT blocks"]
    H --> I["Physical Module（仅插在最后一个 block 之后）"]
    F -->|"随机扰动后作专家激活信号"| I
    G -->|"科学计数法 + 线性映射 + 时间步嵌入，经 AdaLN 注入"| I
    I --> J["Mixture-of-Physical-Experts Attention：一个注意力头对应一类物理现象"]
    J --> K["输出投影，生成视频"]
    I --> L["Physical Classifier 预测类别，多标签 BCE 监督"]
  end
  L --> M["总损失 = 扩散损失 + λ·Lpc / (1 + Lpc.detach)"]
```

图依据：论文 §3.1-§3.2 数据构建（Fig. 3）、§4 Method（Fig. 4，Eq. 1-3）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 168/571 |
| 分组 | 51 General Interactive Frameworks |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2503.08153> |
| 代码/项目 | <https://github.com/360CVGroup/WISA> |

## 核心机制（归纳）

### 策展导读要点

World simulator assistant for physics-aware text-to-video generation.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2503.08153) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **51 General Interactive Frameworks** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「WISA」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **51 General Interactive Frameworks**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`360CVGroup/WISA@35f0cd1`）：** 仓内含 141 个源码/配置条目，关键入口为 `examples/_legacy/training/mochi-1/train.sh`, `examples/_legacy/training/train_image_to_video_lora.sh`, `examples/_legacy/training/train_image_to_video_sft.sh`。

### 源码运行时序图

已浅克隆并核查官方仓库 `360CVGroup/WISA@35f0cd1`（141 个源码/配置条目；入口文件：`examples/_legacy/training/mochi-1/train.sh`, `examples/_legacy/training/train_image_to_video_lora.sh`, `examples/_legacy/training/train_image_to_video_sft.sh`, `examples/_legacy/training/train_text_to_video_lora.sh`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "examples/_legacy/training/mochi-1/train.sh"
    participant Runner as "examples/_legacy/training/train_image_to_video_lora.sh"
    participant Repo as "360CVGroup/WISA Core"
    User->>Entry: 启动执行（bash git clone https://github.com/360CVGroup/WISA.git）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Repo-->>Entry: 输出训练权重 / 运行状态或配置环境
    User->>Runner: 调用下游脚本（examples/_legacy/training/train_image_to_video_lora.sh）
    Runner->>Repo: 执行前向预测 / 推理采样 / 评测指标计算
    Repo-->>User: 返回评估结果或生成序列输出
```

图依据：仓库 `360CVGroup/WISA`（commit `35f0cd1`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2503_08153_wisa-world-simulator-assistant-for-physi.md`](../../sources/papers/sun_awesome_wm_2503_08153_wisa-world-simulator-assistant-for-physi.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2503.08153>
- [arXiv PDF](https://arxiv.org/pdf/2503.08153)：已通读方法部分（实验与附录以略读为准）：§3 数据构建、§4 Method、§5.1 实验设定，其余实验与分析略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2503.08153)
