---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2506.18897"
venue: "arXiv 2025"
summary: "Unified visual imagination and control via hierarchical world models."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2506_18897_mind-unified-visual-imagination-and-cont.md
sources:
  - ../../sources/papers/sun_awesome_wm_2506_18897_mind-unified-visual-imagination-and-cont.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# MinD

**MinD: Unified Visual Imagination and Control via Hierarchical World Models** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 202/571** 篇，分组 **62 Joint WAM & Unified VLA-World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Unified visual imagination and control via hierarchical world models.（arXiv 当前版本题为《MinD: Learning A Dual-System World Model for Real-Time Planning and Implicit Risk Analysis》；本页沿用清单所列题名）

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Unified visual imagination and control via hierarchical world models.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["初始观测 v0 + 语言指令 l"] --> LO["LoDiff-Visual（慢速）\n低频视频生成器，潜空间扩散\n长扩散日程 T′"]
    LO -->|"推理时仅做单步去噪，得到含噪未来视觉潜变量 v_T′-1"| DM["DiffMatcher\n映射为紧凑特征 z"]
    DM --> HI["HiDiff-Policy（快速）\n较小的 DiT，较短扩散日程 T″\n以 z 为条件单次前向"]
    HI --> ACT["高频动作序列 a_1:T″"]
    subgraph TRAIN["异步联合训练"]
        direction TB
        T1["L_total = λv·L_video + λa·L_action + λalign·L_align"]
        T2["L_align（diffusion-forcing）\n令含噪潜变量与干净潜变量经 DiffMatcher 的输出一致\n（干净侧 stop-gradient）"]
        T1 --- T2
    end
    TRAIN -.训练.-> DM
```

图依据：论文 Method 各小节 / Fig.3、式 (2)–(6)。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 202/571 |
| 分组 | 62 Joint WAM & Unified VLA-World Models |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2506.18897> |
| 项目页 | <https://manipulate-in-dream.github.io/> |

## 核心机制（归纳）

### 策展导读要点

Unified visual imagination and control via hierarchical world models.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2506.18897) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **62 Joint WAM & Unified VLA-World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「MinD」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **62 Joint WAM & Unified VLA-World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2506.18897 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2506_18897_mind-unified-visual-imagination-and-cont.md`](../../sources/papers/sun_awesome_wm_2506_18897_mind-unified-visual-imagination-and-cont.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2506.18897>
- [arXiv PDF](https://arxiv.org/pdf/2506.18897)：已通读方法部分（实验与附录以略读为准）：方法部分 Method: Manipulation in Dream（Hierarchical Diffusion Framework、DiffMatcher、Asynchronous Co-Training、Inference via Single-Step Prediction，含 Fig.3、式 2–6）及实现细节开头；风险分析段仅略读。注：当前 arXiv 版本标题为 MinD: Learning A Dual-System World Model for Real-Time Planning and Implicit Risk Analysis，与页面所列早期标题不同
- 核对（2026-11-02）：查 arXiv 摘要页版本史：v1（2025-06-23）题 MinD: Unified Visual Imagination and Control via Hierarchical World Models，v2（2025-08-20，现行）改题；本页题名对应 v1；已补题名变化说明；本次只核对版本史与题名，流程图及方法细节未重读，沿用此前核对。

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2506.18897)
