---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2026-12-07
arxiv: "2308.04079"
venue: "ACM Transactions on Graphics 42(4), 2023"
summary: "RCL Awesome WAM 清单收录（Components of WAMs）；细节以原文 PDF / 项目页为准。"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/repos/gaussian-splatting-graphdeco.md
  - ../../sources/papers/rcl_awesome_wam_2308_04079_3d-gaussian-splatting-for-real-time-radi.md
  - ../../sources/papers/3d_gaussian_splatting_arxiv_2308_04079.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original:
  - ../../sources/papers/3d_gaussian_splatting_arxiv_2308_04079.md
---

# 3D Gaussian Splatting for Real-Time Radiance Field Rendering

**3D Gaussian Splatting for Real-Time Radiance Field Rendering** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 064/564** 篇，分组 **Components of WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

RCL Awesome WAM 清单收录（Components of WAMs）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（Components of WAMs）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IMGS["静态场景多视角图像"] --> SFM["SfM 标定相机, 副产物稀疏点云"]
    SFM --> INIT["初始化 3D Gaussians: 位置 mu, 缩放 s, 旋转四元数 q, 不透明度 alpha, SH 系数 (初始协方差取最近三点平均距离的各向同性)"]
    INIT --> PROJ["相机投影: 3D 协方差 -> 2D splat 协方差"]
    PROJ --> RAST["可微 tile 光栅化: 16x16 tile 视锥裁剪, GPU radix sort, 前到后 alpha-blending"]
    RAST --> IMG["渲染图像"]
    IMG --> LOSS["与训练视图比较: L = (1 - lambda) * L1 + lambda * D-SSIM"]
    LOSS -->|"反向传播 (显式推导梯度)"| OPT["SGD 更新全部 Gaussian 参数"]
    OPT --> ADC{"Adaptive Density Control (warm-up 之后每 100 次迭代)"}
    ADC --> RM["删除 alpha 低于阈值的近透明 Gaussians; 每 N=3000 次迭代把 alpha 置近零"]
    ADC --> CL["视空间位置梯度大且 Gaussian 小: clone (欠重建)"]
    ADC --> SP["视空间位置梯度大且 Gaussian 大: split 为两个, 尺度除以 1.6 (过重建)"]
    RM --> PROJ
    CL --> PROJ
    SP --> PROJ
```

图依据：论文 §3 Overview、§4 可微 3D Gaussian、§5 优化与自适应密度控制、§6 快速可微光栅化 / Fig.2、Fig.4

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 064/564 |
| 分组 | Components of WAMs |
| 出处 | ACM Transactions on Graphics 42(4), 2023 |
| 论文 | <https://doi.org/10.1145/3592433> |
| 子类 / 象限 | Spatial perception & geometry · 三维表示与状态估计 · 不适用 |

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（Components of WAMs）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://doi.org/10.1145/3592433) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Components of WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「3D Gaussian Splatting for Real-Time Radiance Field Rendering」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Components of WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as train.py
  participant B as Scene
  participant C as GaussianModel
  participant D as 渲染器
  A->>B: 从相机标定与数据装配场景
  B->>C: 准备高斯初始化
  A->>D: 按训练相机渲染
  D->>A: 返回 RGB 和梯度所需统计
  A->>A: 由重建损失反向传播
  A->>C: 迭代优化并调节点密度
```

以原版 3D Gaussian Splatting 训练为例。

> 核对依据（2026-12-07）：[`graphdeco-inria/gaussian-splatting@54c035f7`](https://github.com/graphdeco-inria/gaussian-splatting/tree/54c035f7834b564019656c3e3fcc3646292f727d) 的 [`README.md`](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/README.md)、[`train.py`](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/train.py)、[`scene/__init__.py`](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/scene/__init__.py)、[`gaussian_renderer/__init__.py`](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/gaussian_renderer/__init__.py)。

## 常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 工程实践

按官方管线准备图像和相机位姿，保留训练视角、渲染分辨率和高斯密度控制设置。

## 局限

论文评测的是给定场景的视图合成与实时渲染。对动态、遮挡严重或未观测区域，需要另外检查重建质量。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [3D Gaussian Splatting 官方实现](../../sources/repos/gaussian-splatting-graphdeco.md)

- [`sources/papers/rcl_awesome_wam_2308_04079_3d-gaussian-splatting-for-real-time-radi.md`](../../sources/papers/rcl_awesome_wam_2308_04079_3d-gaussian-splatting-for-real-time-radi.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- [3DGS 奠基论文与作者代码归档](../../sources/papers/3d_gaussian_splatting_arxiv_2308_04079.md)
- 论文：<https://doi.org/10.1145/3592433>
- [arXiv PDF](https://arxiv.org/pdf/2308.04079)：已通读方法部分（实验与附录以略读为准）：§3-§6 方法全部；§7 实现与实验略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://doi.org/10.1145/3592433)
