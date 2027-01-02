---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2027-01-02
arxiv: "2606.20521"
venue: "arXiv 2026"
summary: "Systematic study comparing egocentric human video and teleoperated real-robot trajectories as pretraining data sources. Models pretrained on egocentric data achieve 24% lower validation loss, and 52.5% and 90% higher suc"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
sources:
  - ../../sources/papers/sun_awesome_ego_2606_20521_humanscale-egocentric-human-video-can-ou.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
original: ../../sources/papers/sun_awesome_ego_2606_20521_humanscale-egocentric-human-video-can-ou.md
authors:
  - "Juncheng Ma"
  - "Jianxin Bi"
  - "Yufan Deng"
  - "Xuanran Zhai"
  - "Kewei Zhang"
  - "Ye Huang"
  - "Bo Liang"
  - "Shukai Gong"
  - "Jiankai Tu"
  - "Xiaotian Tang"
  - "Jiaxin Li"
  - "Kaiqi Chen"
  - "Duomin Wang"
  - "Yuqi Wang"
  - "Bingyi Kang"
  - "Eric Huang"
  - "Zhiyang Dou"
  - "Zhen Dong"
  - "Enze Xie"
  - "Wojciech Matusik"
  - "Tat-Seng Chua"
  - "Daquan Zhou"
---

# HumanScale

**HumanScale: Egocentric Human Video Can Outperform Real-Robot Data for Embodied Pretraining** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 089/249** 篇，分组 **27 Embodied AI & Vision-Language-Action Ego-VLA**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2606.20521v1 作者元数据](https://arxiv.org/abs/2606.20521v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Systematic study comparing egocentric human video and teleoperated real-robot trajectories as pretraining data sources. Models pretrained on egocentric data achieve 24% lower validation loss, and 52.5% and 90% higher success rates on in-distribution and out-of-distribution tasks respectively

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- Systematic study comparing egocentric human video and teleoperated real-robot trajectories as pretraining data sources. Models pretrained on egocentric data achieve 24% lower validation loss, and 52.5% and 90% higher success rates on in-distribution and out-of-distribution tasks respectively
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph S1["Stage 1：预训练（各 5,000 小时，控制变量）"]
        E["第一人称人类视频<br/>取自 HumanNet 的 egocentric 部分<br/>重定向手部姿态 → 估计末端位姿与夹爪状态（伪动作标签）"]
        RB["真实机器人数据<br/>多本体遥操作轨迹，含精确末端位姿与夹爪状态"]
    end
    M["自回归 World Action Model（Mix-of-Transformers）<br/>视频专家初始化自 Wan 2.2，动作专家经插值初始化"]
    E --> M
    RB --> M
    M --> S2["Stage 2：后训练<br/>AgiBot World 的 15 个操作任务 × 100 条专家示教 = 1,500 条轨迹<br/>后训练数据、算力与评测协议保持固定"]
    S2 --> EVS["评测：Seen（15 个后训练任务的留出轨迹）<br/>flow-matching 动作验证损失"]
    S2 --> EVU["评测：Unseen（分布外任务）<br/>flow-matching 动作验证损失"]
    S2 --> REAL["真机验证：AgiBot 双臂平台 3 个任务<br/>分布内 / 分布外物体"]
```

图依据：论文 §3（Stage 1/2 与评测协议）、§4.3（实验对照设计，非新算法）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 089/249 |
| 分组 | 27 Embodied AI & Vision-Language-Action Ego-VLA |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2606.20521> |

## 核心机制（归纳）

### 策展导读要点

Systematic study comparing egocentric human video and teleoperated real-robot trajectories as pretraining data sources. Models pretrained on egocentric data achieve 24% lower validation loss, and 52.5% and 90% higher success rates on in-distribution and out-of-distribution tasks respectively

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.20521) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **27 Embodied AI & Vision-Language-Action Ego-VLA** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「HumanScale」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **27 Embodied AI & Vision-Language-Action Ego-VLA**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 工程实践

- 官方仓聚焦 HumanNet / RoVid-X 大规模第一视角人类视频数据与 Open-HumanWAM 资产；源码包含 `src/dataset/rovid-x/infer_depth_multi_gpu.py`、`infer_track_cotracker_multi_gpu.py` 等多 GPU 几何/点跟踪标注管线。

## 源码运行时序图

以下时序基于 `DAGroup-PKU/HumanNet @ a41f903` 中的 `src/dataset/rovid-x/infer_depth_multi_gpu.py` 与 `infer_track_cotracker_multi_gpu.py` 整理：

```mermaid
sequenceDiagram
    autonumber
    actor Pipe as 数据处理调度
    participant Dep as infer_depth_multi_gpu.py
    participant Trk as infer_track_cotracker_multi_gpu.py
    participant Tools as tools/ (VideoDepthAnything & CoTracker)
    participant HF as Hugging Face (HumanNet / Open-HumanWAM)

    Pipe->>Dep: 传入人类第一视角视频目录多卡并行推理解算深度
    Dep->>Tools: 调用 Metric VideoDepthAnything (vitl/vits) 生成公制深度序列
    Pipe->>Trk: 启动多卡 CoTracker 密集点跟踪标注
    Trk->>Tools: 提取跨帧关键手物轨迹并写出标注文件
    Tools-->>HF: 输出供 Open-HumanWAM 与 VLA 预训练的数据集资产
```

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2606_20521_humanscale-egocentric-human-video-can-ou.md`](../../sources/papers/sun_awesome_ego_2606_20521_humanscale-egocentric-human-video-can-ou.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2606.20521>
- [arXiv PDF](https://arxiv.org/pdf/2606.20521)：已通读方法部分（实验与附录以略读为准）：摘要、§3 具身预训练设定、§4 实验设定与 §4.3 真机实验；§2 与附录略读

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2606.20521)
