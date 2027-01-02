---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2609.09155"
venue: "2026"
summary: "SyncWorld interprets robot commands through a short visual calibration context, then predicts proposed actions’ consequences with a video diffusion model. Calibration-conditioned training and distillation also support hi"
original: ../../sources/papers/rcl_awesome_wam_2609_09155_syncworld-visual-calibration-enables-wor.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2609_09155_syncworld-visual-calibration-enables-wor.md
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
  - "Yuncong Yang"
  - "Zhengtao Han"
  - "Furkan Ozyurt"
  - "Zeyuan Yang"
  - "Han Yang"
  - "Junyi Cao"
  - "Haoyu Zhen"
  - "Yilun Du"
  - "Chuang Gan"
---

# SyncWorld

**SyncWorld: Visual Calibration Enables World Models as Zero-Shot Simulators** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 488/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2609.09155v2 作者元数据](https://arxiv.org/abs/2609.09155v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

SyncWorld interprets robot commands through a short visual calibration context, then predicts proposed actions’ consequences with a video diffusion model. Calibration-conditioned training and distillation also support history-only prediction. It improves held-out video metrics and selected LIBERO policy outcomes, bu...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- SyncWorld interprets robot commands through a short visual calibration context, then predicts proposed actions’ consequences with a video diffusion model. Calibration-conditioned training and distillation also support history-only prediction. It improves held-out video metrics and selected LIBERO policy outcomes, bu...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph CAL["校准上下文构造（每个 setup s）"]
        A1["采集校准 episode：每个自由度 d 随机执行 +d 或 −d 后回到标称位姿<br/>（不含夹爪）"] --> A2["确定性抽取 12 个有符号运动片段 C(s,d,σ)<br/>按固定规范顺序拼接为校准前缀 C^s"]
    end
    subgraph TRAIN["训练"]
        T1["动作坐标增强：对校准、历史、未来动作块<br/>施加同样的符号翻转 / 轴置换 / 平移缩放，视频不变"]
        T2["校准蒸馏：带校准的 teacher 输入<br/>vs 去掉校准的 student 输入，student 匹配 teacher 预测"]
    end
    A2 --> W["SyncWorld：DiT 世界模型<br/>输入 校准 C^s + 交互历史 H_t + 未来动作块 A_t<br/>预测未来视频 I_t+1:t+H"]
    T1 -.-> W
    T2 -.-> W
    subgraph RANK["零样本策略改进：世界模型排序（GPC-RANK 框架）"]
        R1["VLA 策略 π：由观测 O_t 与指令 l<br/>采样 K 个候选动作块"] --> W
        W --> R2["对每个候选，预测未来视觉结果（多视角）"]
        R2 --> R3["VLM 结果评估器按指令给 rollout 打分 s(k)"]
        R3 --> R4["选 k* = argmax s(k)，执行该动作块并重复"]
    end
```

图依据：论文 §3.1–3.3 / Fig.2、Fig.3、Fig.4（式 1–6）

## 核心机制（归纳）

### 策展导读要点

SyncWorld interprets robot commands through a short visual calibration context, then predicts proposed actions’ consequences with a video diffusion model. Calibration-conditioned training and distillation also support history-only prediction. It improves held-out video metrics and selected LIBERO policy outcomes, bu...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 488/564 |
| 分组 | WAMs |
| 出处 | 2026 |
| 论文 | <https://arxiv.org/abs/2609.09155> |
| 子类 / 象限 | 视觉规划与IDM · 泛化与动作对齐 · 四象限外 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2609.09155) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「SyncWorld」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2609_09155_syncworld-visual-calibration-enables-wor.md`](../../sources/papers/rcl_awesome_wam_2609_09155_syncworld-visual-calibration-enables-wor.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2609.09155>
- [arXiv PDF](https://arxiv.org/pdf/2609.09155)：已通读方法部分（实验与附录以略读为准）：摘要、§1、§3.1–3.4；§4 实验与附录略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2609.09155)
