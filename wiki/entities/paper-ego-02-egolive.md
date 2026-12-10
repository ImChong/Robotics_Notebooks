---
type: entity
tags: [paper, egocentric, ego-survey, embodied-ai, jd]
status: complete
updated: 2026-12-10
arxiv: "2604.23570"
code: "https://robotdata-market.jdcloud.com/console/market"
summary: "大规模真实家政/零售等任务导向 Ego 数据，把「人类视频」推向机器人任务数据。"
original: ../../sources/papers/ego_survey_02_egolive.md
sources:
  - ../../sources/papers/ego_survey_02_egolive.md
  - ../../sources/blogs/wechat_embodied_ai_lab_ego_9_papers_survey.md
  - ../../sources/papers/ego_9_papers_catalog.md
related:
  - ../overview/ego-9-papers-technology-map.md
  - ../overview/ego-category-01-data-collection.md
  - ./paper-joyai-ra-05.md
---

# EgoLive

**EgoLive** 收录于 [具身智能研究室 · Ego 9 篇专题](https://mp.weixin.qq.com/s/4JQ1xa-cJ7J1ep_e4txNnA) **第 02/9** 篇，归类为 **01 数据采集**。

## 一句话定义

大规模真实家政/零售等任务导向 Ego 数据，把「人类视频」推向机器人任务数据。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称视角感知与控制 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |

## 为什么重要

- EgoLive 更像是在回答另一个问题：第一视角数据不能只停留在“日常视频”，它要尽量靠近机器人未来要做的任务。
- 论文强调的是大规模、真实场景、任务导向和多模态标注。它覆盖家政、零售等真实工作场景，目标很明确：给机器人学习提供更接近部署环境的数据。

## 流程总览

本图画论文自述的数据采集与自动标注流程（数据集本身无训练方法）。

```mermaid
flowchart TD
    A["JoyEgoCam 头戴双目采集<br/>2160×2160 @60Hz 立体 RGB + 200Hz IMU + 标定与触发时间戳"] --> B[去畸变、左右视图分离、内参标定]
    B --> C["运动跟踪<br/>HaMeR 两阶段：单目估计 MANO 参数"]
    B --> D["相机自运动：ORB-SLAM3<br/>融合双目 RGB 与 IMU"]
    B --> E["语义理解：检测手与交互物体<br/>BoT-SORT 跟踪，SAM2 分割"]
    B --> F["3D 重建：FoundationStereo<br/>稠密深度 1152×1152"]
    E --> G[按手-物体检测与跟踪结果切分子任务片段]
    G --> H["微调 Qwen3-VL-32B<br/>多阶段推理生成细粒度指令描述"]
    C --> I["第二阶段：立体优化<br/>得到满足 2D 投影约束的 3D 手部关键点"]
    F --> I
    C --> J[手腕/手部关节 6D 轨迹]
    D --> J
    I --> J
    J --> K["多模态标注：轨迹 + 语义 + 3D 重建"]
    H --> K
    F --> K
```

图依据：论文 §3.1 数据采集、§3.2 自动标注 / Fig.3。

## 核心机制（归纳）

### 1）策展导读要点

EgoLive 更像是在回答另一个问题：第一视角数据不能只停留在“日常视频”，它要尽量靠近机器人未来要做的任务。

### 2）策展导读要点

论文强调的是大规模、真实场景、任务导向和多模态标注。它覆盖家政、零售等真实工作场景，目标很明确：给机器人学习提供更接近部署环境的数据。

### 3）策展导读要点

我觉得这类数据集有一个重要意义：它把“人类视频”从泛泛的视频资源，往 **机器人任务数据** 方向推了一步。机器人不只是需要看到世界，还要知道一个任务通常怎么开始、怎么推进、哪里容易失败、人在执行时会怎样调整。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 02/9 |
| 分组 | 01 数据采集 |
| 出处 | 2026 · arXiv |
| 论文/项目 | <https://arxiv.org/abs/2604.23570> |
| 代码/项目 | <https://robotdata-market.jdcloud.com/console/market> |

## 结论

**EgoLive 的赌注在数据分布而非模型：把第一视角采集从「日常视频」挪到家政、零售这类任务导向的真实工作场景，让人类视频更接近机器人未来的部署环境。**

- 差异化在采集口径——**大规模、真实场景、任务导向、多模态标注**；价值在于让机器人不只「看到世界」，还能学到一个任务怎么开始、怎么推进、哪里容易失败、人在执行时会怎样调整。
- 边界很明确：Ego 视频不天然等于机器人策略数据，仍需重建、对齐、重定向与物理过滤，本页定位在 [01 数据采集](../overview/ego-category-01-data-collection.md) 层而非策略层。
- 本页为策展编译，量化 benchmark、消融与实机指标以原文 PDF / 项目页为准；数据入口挂在京东云 robotdata-market 控制台。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作对比

- 与 [ego-9-papers-technology-map](../overview/ego-9-papers-technology-map.md)、[ego-category-01-data-collection](../overview/ego-category-01-data-collection.md)、[paper-joyai-ra-05](./paper-joyai-ra-05.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. Ego 视频不会天然等于机器人策略数据；须经过重建、对齐、重定向与物理过滤。

## 关联页面

- 技术地图：[ego-9-papers-technology-map.md](../overview/ego-9-papers-technology-map.md)
- 分类 hub：[ego-category-01-data-collection.md](../overview/ego-category-01-data-collection.md)
- 策略侧消费示例：[JoyAI-RA 0.5](./paper-joyai-ra-05.md) — 把 EgoLive **20K+ h** 人视频当主缩放轴的 VLWA 系统（arXiv:2608.05674）
- 原始 source：[ego_survey_02_egolive.md](../../sources/papers/ego_survey_02_egolive.md)
- [机器人学习数据管线 · Robot Learning Data Pipelines](../methods/robot-learning-data-pipelines.md)：EgoLive 围绕头戴双目与 IMU 采集、时间同步和自动标注流程构建大规模家政与零售第一视角数据集，服务具身策略训练。
- [Visual 3D Reconstruction · 视觉三维重建流程](../methods/visual-3d-reconstruction.md)：EgoLive 利用 ORB-SLAM3 自运动估计、HaMeR 手部重建与 FoundationStereo 稠密深度，从第一视角立体视频恢复三维场景与交互几何。

## 参考来源

- [ego_survey_02_egolive.md](../../sources/papers/ego_survey_02_egolive.md) — Ego 9 篇策展摘录
- [ego_9_papers_catalog.md](../../sources/papers/ego_9_papers_catalog.md) — 9 篇总表
- [wechat_embodied_ai_lab_ego_9_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_ego_9_papers_survey.md) — 微信公众号编译导读
- 论文/项目：<https://arxiv.org/abs/2604.23570>
- [arXiv PDF](https://arxiv.org/pdf/2604.23570)：已通读方法部分（实验与附录以略读为准）：§3.1 数据采集、§3.2 自动标注、Fig.3

## 推荐继续阅读

- [Ego 9 篇技术地图](../overview/ego-9-papers-technology-map.md)
- [人形 RL 身体系统栈](../overview/humanoid-rl-motion-control-body-system-stack.md)
