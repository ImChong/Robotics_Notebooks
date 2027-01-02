---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2512.06628"
venue: "2025"
summary: "RCL Awesome WAM 清单收录（Benchmarks & simulators）；细节以原文 PDF / 项目页为准。"
original: ../../sources/papers/rcl_awesome_wam_2512_06628_mind-v-hierarchical-world-model-for-long.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2512_06628_mind-v-hierarchical-world-model-for-long.md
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
  - "Ruicheng Zhang"
  - "Mingyang Zhang"
  - "Jun Zhou"
  - "Xiaofan Liu"
  - "Zunnan Xu"
  - "Zhizhou Zhong"
  - "Puxin Yan"
  - "Haocheng Luo"
  - "Xiu Li"
---

# MIND-V

**MIND-V: Hierarchical World Model for Long-Horizon Robotic Manipulation with RL-based Physical Alignment** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 034/564** 篇，分组 **Benchmarks & simulators**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2512.06628v4 作者元数据](https://arxiv.org/abs/2512.06628v4)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

RCL Awesome WAM 清单收录（Benchmarks & simulators）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（Benchmarks & simulators）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TB
  IN["初始观测 I0 + 长程指令 L"] --> SRH
  subgraph SRH["Semantic Reasoning Hub（SRH）"]
    V["VLM（Gemini-2.5-Pro）：拆成有序原子子任务 SubTask(ActionType, Object, Destination)"]
    AF["Affordance 定位器（Affordance-R1）：物体 mask 与交互点"]
    TR["VLM 规划轨迹：平滑曲线离散为逐帧航点"]
    V --> AF --> TR
  end
  SRH --> BSB["Behavioral Semantic Bridge（BSB）：物体表征 + 分解协作轨迹（pre / interact / post）+ 阶段转换帧"]
  BSB --> MVG
  subgraph MVG["Motor Video Generator（MVG，CogVideoX-5B 初始化的 DiT）"]
    G1["时空引导张量 T×C×H×W"] --> G2["Motion Embedding（时空卷积）得 G"]
    G2 --> G3["DiT 每个 block 内加性融合 G，去噪生成子任务视频"]
  end
  SRH -->|"K 个候选 BSB"| MVG
  MVG -->|"K 个短视频 rollout"| J["VLM 评审：任务成功 / 物理合理性 / 视觉质量"]
  J -->|"达到成功阈值：选最优，进入下一子任务"| NEXT["下一子任务"]
  J -->|"未达到：结构化文字反馈"| SRH
  subgraph TRAIN["MVG 训练"]
    T1["阶段 1：SFT（BSB 条件去噪）"] --> T2["阶段 2：GRPO 后训练，奖励 = 物理 PFC（V-JEPA2）+ VLM 美学"]
  end
  TRAIN -.-> MVG
```

图依据：论文 §3.1 Framework / Fig.2、Fig.3、§3.2 Staged Visual Future Rollouts、§3.3 MVG Training

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（Benchmarks & simulators）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 034/564 |
| 分组 | Benchmarks & simulators |
| 出处 | 2025 |
| 论文 | <https://arxiv.org/abs/2512.06628> |
| 子类 / 象限 | 神经世界模拟器 · 训练优化与蒸馏 · 不适用 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2512.06628) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Benchmarks & simulators** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「MIND-V」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Benchmarks & simulators**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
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

- [`sources/papers/rcl_awesome_wam_2512_06628_mind-v-hierarchical-world-model-for-long.md`](../../sources/papers/rcl_awesome_wam_2512_06628_mind-v-hierarchical-world-model-for-long.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2512.06628>
- [arXiv PDF](https://arxiv.org/pdf/2512.06628)：已通读方法部分（实验与附录以略读为准）：§3.1 Framework、§3.2 Staged Visual Future Rollouts、§3.3 MVG Training、§4.1 Experiment Settings

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2512.06628)
