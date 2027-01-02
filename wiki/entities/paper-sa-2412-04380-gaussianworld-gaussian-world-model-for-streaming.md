---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2412.10373"
venue: "arXiv 2024"
code: https://github.com/zuosc19/GaussianWorld
summary: "Gaussian world model for streaming 3D occupancy prediction."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
  - ./paper-occanyscene.md
sources:
  - ../../sources/papers/sun_awesome_wm_2412_04380_gaussianworld-gaussian-world-model-for-s.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/repos/zuosc19-gaussianworld.md
  - ../../sources/papers/sa-2412-04380-gaussianworld-gaussian-world-model-for-streaming_arxiv_2412_10373.md
original:
  - ../../sources/papers/sa-2412-04380-gaussianworld-gaussian-world-model-for-streaming_arxiv_2412_10373.md
authors:
  - "Sicheng Zuo"
  - "Wenzhao Zheng"
  - "Yuanhui Huang"
  - "Jie Zhou"
  - "Jiwen Lu"
---

# GaussianWorld

**GaussianWorld: Gaussian World Model for Streaming 3D Occupancy Prediction** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 436/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2412.10373v1 作者元数据](https://arxiv.org/abs/2412.10373v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Gaussian world model for streaming 3D occupancy prediction.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Gaussian world model for streaming 3D occupancy prediction.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    G0["上一帧 3D 语义 Gaussians g_(T-1) (位置 p, 尺度 s, 旋转 r, 语义概率 c, 时序特征 f)"] --> AL["Align: 按自车轨迹对全场景做全局仿射变换"]
    AL --> DROP["丢弃超出范围的 Gaussians"]
    DROP --> COMP["在新观测区域均匀采样随机初始化 Gaussians (保持总数不变)"]
    X["当前帧多相机图像 x_T -> ResNet101-DCN + FPN 多尺度特征"] --> WL
    COMP --> WL
    subgraph WL["Gaussian world layers (多层)"]
        SE["自编码: 体素化 + 3D 稀疏卷积"] --> CA["交叉注意力: 可变形注意力与图像特征交互"]
        CA --> UR["统一精修块"]
    end
    UR --> MV["运动模式: 按语义概率划分动态 / 静态 Gaussians, 仅更新动态 Gaussians 位置, 并更新历史 Gaussians 全部属性"]
    UR --> PM["感知模式: 预测新补全 Gaussians 的全部属性"]
    MV --> REF["若干 refinement 层微调所有属性"]
    PM --> REF
    REF --> GT["当前帧 Gaussians g_T"]
    GT --> OCC["感知头 -> 当前帧 3D 语义占据"]
    GT -.->|"流式: 作为下一帧的历史 Gaussians"| G0
```

图依据：论文 §3.2 / Fig.2-4。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 436/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2412.10373> |
| 代码/项目 | <https://github.com/zuosc19/GaussianWorld> |

## 核心机制（归纳）

### 策展导读要点

Gaussian world model for streaming 3D occupancy prediction.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2412.10373) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「GaussianWorld」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 原文核对

nuScenes 同一对照中，表 1 的 mIoU 为 22.13，表 2 的资源对照为 21.87 且单卡 228 ms。这两表来自不同配置。消融中不补新区域会导致训练崩溃，静态区域仍有跨帧不一致。

[2412.10373v1 PDF](https://arxiv.org/pdf/2412.10373v1) 的§§3–5，表 1–5，运动分解消融。GaussianWorld 显式区分自车运动、动态物体运动和新区域进入视野，以高斯更新流式占据。nuScenes 的 mIoU 与端到端控制成功属于不同指标。详见[原文归档](../../sources/papers/sa-2412-04380-gaussianworld-gaussian-world-model-for-streaming_arxiv_2412_10373.md)。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as train_stream.sh
  participant T as train_stream.py
  participant D as nuScenes loader
  participant M as GaussianSegmentorStream
  U->>T: torchrun 传入流式配置
  T->>D: 按序列读多视角帧与元数据
  D->>T: 返回训练批
  T->>M: 输入图像和历史锚点
  M->>T: 返回占据预测用于损失和优化
```

图覆盖流式训练。序列内需要保持历史锚点、位姿与帧索引一一对应。

> 核对依据（2026-12-08）：[`zuosc19/GaussianWorld@b43629ea`](https://github.com/zuosc19/GaussianWorld/tree/b43629eaecffd5a7cbaac1a55517766e6263e4fc) 的 [`scripts/train_stream.sh`](https://github.com/zuosc19/GaussianWorld/blob/b43629eaecffd5a7cbaac1a55517766e6263e4fc/scripts/train_stream.sh)、[`train_stream.py`](https://github.com/zuosc19/GaussianWorld/blob/b43629eaecffd5a7cbaac1a55517766e6263e4fc/train_stream.py)、[`model/segmentor/gaussian_segmentor_stream.py`](https://github.com/zuosc19/GaussianWorld/blob/b43629eaecffd5a7cbaac1a55517766e6263e4fc/model/segmentor/gaussian_segmentor_stream.py)。

## 工程实践

保留相同序列长度、图像分辨率与评测硬件，再比较时间融合对占据、延迟和显存的影响。

## 常见误区与局限

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)
- 跨室内外前馈占据对照：[OccAnyScene](./paper-occanyscene.md)

## 参考来源

- [原文归档](../../sources/papers/sa-2412-04380-gaussianworld-gaussian-world-model-for-streaming_arxiv_2412_10373.md)
- [官方实现及版本](../../sources/repos/zuosc19-gaussianworld.md)
- [`sources/papers/sun_awesome_wm_2412_04380_gaussianworld-gaussian-world-model-for-s.md`](../../sources/papers/sun_awesome_wm_2412_04380_gaussianworld-gaussian-world-model-for-s.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2412.10373>
- [arXiv PDF](https://arxiv.org/pdf/2412.10373)：已通读方法部分（实验与附录以略读为准）：§3.1-§3.2 方法与 §4.3 实现细节；附录 Evolution Layer 段略读
- 编号核对（2026-11-02）：上游清单登记的 2412.04380 经 arXiv 官方记录核对为《EmbodiedOcc: Embodied 3D Occupancy Prediction for Vision-based Online Scene Understanding》，与本页论文不符；已更正为 2412.10373《GaussianWorld: Gaussian World Model for Streaming 3D Occupancy Prediction》。

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2412.10373)
