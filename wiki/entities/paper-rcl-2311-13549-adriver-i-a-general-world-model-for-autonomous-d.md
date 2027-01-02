---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2311.13549"
venue: "2023"
summary: "RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。"
original: ../../sources/papers/rcl_awesome_wam_2311_13549_adriver-i-a-general-world-model-for-auto.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2311_13549_adriver-i-a-general-world-model-for-auto.md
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
  - "Fan Jia"
  - "Weixin Mao"
  - "Yingfei Liu"
  - "Yucheng Zhao"
  - "Yuqing Wen"
  - "Chi Zhang"
  - "Xiangyu Zhang"
  - "Tiancai Wang"
institutions: [ustc]
---

# ADriver-I

**ADriver-I: A General World Model for Autonomous Driving** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 275/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2311.13549v1 作者元数据](https://arxiv.org/abs/2311.13549v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2311.13549v1 同版本原文署名区](https://arxiv.org/html/2311.13549v1)，核对论文标题；明确匹配的已注册机构：University of Science and Technology of China。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["当前帧 I_t + 历史视觉-动作对 (I_t-1,A_t-1)…(I_t-3,A_t-3)"] --> VE["CLIP-ViT-Large 视觉编码 + 2 层 MLP visual adapter → 视觉 tokens"]
    IN --> ACT["控制信号（速度、转角）转文本 → 动作 tokens"]
    VE --> PROMPT["交错 vision-action 对话：system prompt + 视觉 token + 动作 token"]
    ACT --> PROMPT
    PROMPT --> LLM["MLLM（Vicuna-7B-1.5）自回归输出当前控制信号 A'_t"]
    LLM --> VDM["VDM（基于 SD 2.1 + temporal 模块；历史帧与扩散输入拼接，A'_t 经文本条件注入）"]
    IN -->|"历史帧作参考视频控制"| VDM
    VDM --> NEXT["预测后续帧 I'_t+1 … I'_t+4"]
    NEXT -->|"I'_t+1 作为下一时刻的当前帧"| IN
```

图依据：论文 §3.1 / Fig.1（Overall Pipeline）、§3.2 / Fig.2（Prompt Construction）、§3.3（MLLM 与 VDM 分开训练、推理时合并）。

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 275/564 |
| 分组 | WAMs |
| 出处 | 2023 |
| 论文 | <https://arxiv.org/abs/2311.13549> |
| 子类 / 象限 | 联合视频动作建模 · 自动驾驶 · 四象限外 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2311.13549) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「ADriver-I」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2311_13549_adriver-i-a-general-world-model-for-auto.md`](../../sources/papers/rcl_awesome_wam_2311_13549_adriver-i-a-general-world-model-for-auto.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2311.13549>
- [arXiv PDF](https://arxiv.org/pdf/2311.13549)：已通读方法部分（实验与附录以略读为准）：§3.1 架构、§3.2 Prompt 构造、§3.3 训练、§4.1 实现细节

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2311.13549)
