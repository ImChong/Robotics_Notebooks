---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2512.04441"
venue: "2025"
summary: "MindDrive couples action-conditioned BEV scene prediction with anchor refinement and a VLM trajectory scorer. Its main contribution is the connection between future-aware candidate generation and selection. NAVSIM scores"
original: ../../sources/papers/rcl_awesome_wam_2512_04441_minddrive-an-all-in-one-framework-bridgi.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2512_04441_minddrive-an-all-in-one-framework-bridgi.md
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
  - "Bin Sun"
  - "Yaoguang Cao"
  - "Yan Wang"
  - "Rui Wang"
  - "Jiachen Shang"
  - "Xiejie Feng"
  - "Jiayi Lu"
  - "Jia Shi"
  - "Shichun Yang"
  - "Xiaoyu Yan"
  - "Ziying Song"
---

# MindDrive

**MindDrive: An All-in-One Framework Bridging World Models and Vision-Language Model for End-to-End Autonomous Driving** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 428/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2512.04441v2 作者元数据](https://arxiv.org/abs/2512.04441v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

MindDrive couples action-conditioned BEV scene prediction with anchor refinement and a VLM trajectory scorer. Its main contribution is the connection between future-aware candidate generation and selection. NAVSIM scores support planning gains, while incomplete training specifications and inconsistent result reporti...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- MindDrive couples action-conditioned BEV scene prediction with anchor refinement and a VLM trajectory scorer. Its main contribution is the connection between future-aware candidate generation and selection. NAVSIM scores support planning gains, while incomplete training specifications and inconsistent result reporti...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TB
  P["感知模块：多视角相机 + LiDAR 融合为 BEV 特征"] --> FA
  EG["Ego 表征：自车状态 + 初始动作意图（anchor 轨迹 → action token）"] --> FA
  subgraph FA["Future-aware Trajectory Generator（FaTG）"]
    SV["Scene-Variant 特征构造：action token 经双线性插值注入 BEV，得 N 个假设场景"]
    WAM["World Action Model：Transformer 编码 → 2 个 Mamba block 时序 rollout → Transformer 解码未来场景特征"]
    TD["Trajectory Decoder：action token 对当前 + 未来场景特征做 MHCA，解码偏移修正 anchor"]
    SV --> WAM --> TD
  end
  FA -->|"候选轨迹 + 场景 token"| LF
  PR["文本 prompt"] --> LF
  subgraph VLOE["VLM-oriented Evaluator（VLoE）"]
    LF["LaST-Former：场景 / 轨迹 token 编码 + Sentinel Insertion，生成 reasoning token"]
    CR["VLM-Critic：score token 聚合隐状态 → Score Head，输出安全 / 舒适 / 效率 / 合规评分"]
    LF --> CR
  end
  CR --> SEL["聚合多目标得分，选出最终轨迹"]
```

图依据：论文 §3 / Fig.2、Fig.3（WAM）、Fig.4（VLoE）；§3.1 总览段仅读图注与 §3.2、§3.3

## 核心机制（归纳）

### 策展导读要点

MindDrive couples action-conditioned BEV scene prediction with anchor refinement and a VLM trajectory scorer. Its main contribution is the connection between future-aware candidate generation and selection. NAVSIM scores support planning gains, while incomplete training specifications and inconsistent result reporti...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 428/564 |
| 分组 | WAMs |
| 出处 | 2025 |
| 论文 | <https://arxiv.org/abs/2512.04441> |
| 子类 / 象限 | 自动驾驶 · 四象限外 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2512.04441) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「MindDrive」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2512_04441_minddrive-an-all-in-one-framework-bridgi.md`](../../sources/papers/rcl_awesome_wam_2512_04441_minddrive-an-all-in-one-framework-bridgi.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2512.04441>
- [arXiv PDF](https://arxiv.org/pdf/2512.04441)：已通读方法部分（实验与附录以略读为准）：Fig.2 总览图注、§3.2 Future-aware Trajectory Generator、§3.3 VLM-oriented Evaluator

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2512.04441)
