---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2407.05530"
venue: "2024"
summary: "This&That turns an initial image, language and pointing coordinates into a generated video plan, then uses a separate DiVA behavior-cloning controller to follow it with live feedback. Gestures improve intent disambiguati"
original: ../../sources/papers/rcl_awesome_wam_2407_05530_this-that-language-gesture-controlled-vi.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2407_05530_this-that-language-gesture-controlled-vi.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
authors:
  - "Boyang Wang"
  - "Nikhil Sridhar"
  - "Chao Feng"
  - "Mark Van der Merwe"
  - "Adam Fishman"
  - "Nima Fazeli"
  - "Jeong Joon Park"
institutions: [umich, uw]
---

# This&That

**This&That: Language-Gesture Controlled Video Generation for Robot Planning** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 494/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2407.05530v2 作者元数据](https://arxiv.org/abs/2407.05530v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2407.05530v2 同版本原文署名区](https://arxiv.org/html/2407.05530v2)，核对论文标题；明确匹配的已注册机构：University of Michigan、University of Washington。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

This&That turns an initial image, language and pointing coordinates into a generated video plan, then uses a separate DiVA behavior-cloning controller to follow it with live feedback. Gestures improve intent disambiguation in Bridge video generation and simulated block manipulation; real-robot execution remains unte...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- This&That turns an initial image, language and pointing coordinates into a generated video plan, then uses a separate DiVA behavior-cloning controller to follow it with live feedback. Gestures improve intent disambiguation in Bridge video generation and simulated block manipulation; real-robot execution remains unte...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph VDM["语言-手势条件视频扩散模型（基于 Stable Video Diffusion）"]
        ROBOT["机器人视频数据集"] --> FT1["语言条件微调：首帧 I0 + 文本 Ctext，经 CLIP 与 FiLM 调制"]
        ANN["自监督标注：检测并跟踪夹爪与目标物体，得到手势点（2D 高斯扩散）"] --> FT2
        FT1 --> FT2["手势条件训练：冻结 UNet，训练并行 ControlNet 式分支"]
        FT2 --> CAT["分支输入：首帧潜变量 E(I0) + 噪声帧 + 稀疏手势图像，并受语言调制"]
    end
    USER["用户输入：初始图像 + 语言（如 put this to there）+ 2D 指向手势"] --> CAT
    CAT --> PLAN["生成 T 帧视频计划 I0..IT"]
    PLAN --> DIVA
    subgraph BC["DiVA：视频条件行为克隆"]
        OBSV["实时图像观测 ot + 末端位姿 st"] --> RES["ResNet-18 编码"]
        SUB["视频计划子集 τ"] --> RES
        RES --> TL["TokenLearner：每张图压缩到 16 个 token"]
        TL --> ENC["Transformer 编码器：实时观测 token 与视频计划 token 交叉注意力"]
        ENC --> DEC["Transformer 解码器：固定位置嵌入交叉注意力编码器输出"]
    end
    DIVA["视频计划 → DiVA"] --> BC
    DEC --> ACTS["动作块 a(t:t+k)，机器人执行"]
```

图依据：论文 §III Overview、§IV 语言-手势条件视频扩散模型（§IV-A、§IV-B）、§V 视频条件行为克隆（DiVA，Fig.4）。

## 核心机制（归纳）

### 策展导读要点

This&That turns an initial image, language and pointing coordinates into a generated video plan, then uses a separate DiVA behavior-cloning controller to follow it with live feedback. Gestures improve intent disambiguation in Bridge video generation and simulated block manipulation; real-robot execution remains unte...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 494/564 |
| 分组 | WAMs |
| 出处 | 2024 |
| 论文 | <https://arxiv.org/abs/2407.05530> |
| 子类 / 象限 | 视觉规划与IDM · 四象限外 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2407.05530) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「This&That」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 常见误区与局限

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2407_05530_this-that-language-gesture-controlled-vi.md`](../../sources/papers/rcl_awesome_wam_2407_05530_this-that-language-gesture-controlled-vi.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2407.05530>
- [arXiv PDF](https://arxiv.org/pdf/2407.05530)：已通读方法部分（实验与附录以略读为准）：§III 概览、§IV 语言-手势条件视频扩散、§V 视频条件行为克隆；§VI 实验略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2407.05530)
