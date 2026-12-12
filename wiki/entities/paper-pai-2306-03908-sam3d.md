---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, paper, paper]
status: complete
updated: 2026-12-12
arxiv: "2306.03908"
summary: "逐帧用 SAM 生成二维掩码，结合深度和相机位姿反投影，再按共有点的分组重叠自底向上合并临近帧；可与依据几何法向的过分割组合。输出是三维组 ID，不是预设语义类别。"
related:
  - ../methods/fcn-semantic-segmentation.md
  - ../methods/robot-simulation-scene-generation.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/papers/primary_pai_2306_03908.md
  - ../../sources/papers/pai_awesome_2306_03908_sam-3d.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original:
  - ../../sources/papers/primary_pai_2306_03908.md
---

# SAM 3D · SAM3D：将多视角二维掩码融为三维实例分组

## 一句话定义

逐帧用 SAM 生成二维掩码，结合深度和相机位姿反投影，再按共有点的分组重叠自底向上合并临近帧；可与依据几何法向的过分割组合。输出是三维组 ID，不是预设语义类别。

## 英文缩写速查

| 缩写或术语 | 含义 |
|---|---|
| SAM | Segment Anything Model，通用图像分割模型 |
| RGB-D | RGB and Depth，彩色与深度图 |

## 为什么重要

来自预训练二维模型的边界知识可以迁移到几何点云，而无需从头训练三维语义分割器。

## 流程总览

```mermaid
flowchart TD
    IN["带位姿的 RGB-D 帧序列<br/>（ScanNet 场景，无需训练 / 微调）"] --> SAM["逐帧 SAM 自动掩码生成<br/>重叠像素取预测 IoU 最高的 mask id"]
    SAM --> PROJ["按深度与相机内外参把 2D mask 映射到 3D<br/>网格池化（grid pooling）下采样"]
    PROJ --> L0["每帧一个带 mask id 的局部点云 X0"]
    L0 --> BM["双向合并 Bidirectional Merging<br/>相邻两帧点云 X1、X2 建立对应关系"]
    BM --> OV{"重叠点数 > δ × min(两个 mask 点数)？<br/>（δ = 0.5）"}
    OV -->|"是：统一 mask id；X1→X2 与 X2→X1 对称各做一遍"| NEW["合并后的点云，再下采样"]
    OV -->|"否：保留各自 mask"| NEW
    NEW -->|"Bottom-up：相邻点云两两继续合并，重复 ⌈log2 n⌉ 轮"| BM
    NEW -->|"合并为整场景单一点云"| SC["整个场景的 3D mask（SAM3D）"]
    OS["场景的 over-segmentation 结果"] --> ENS
    SC --> ENS["Mask Ensemble：融合 SAM3D 与 over-segmentation"]
    ENS --> OUT["SAM3D (ensembled) 最终 3D 实例分割"]
```

图依据：§2.1–2.4、图 1–5 与 §3–4。这是论文方法图，不是源码运行时序图。

## 评测与指标

论文在 ScanNet 场景给出定性结果，图 5 展示不同尺度的实例掩码；颜色只是组 ID。没有按该图推算语义 mIoU，不能把更细掩码等同于更高任务成功率。

## 工程实践

检查 RGB、深度、内参、外参与点云在同一坐标约定；对照射线投影落点和帧间重叠图，从几帧可人工检查的点云开始。

## 源码运行时序图

[作者仓 sam3d.py](https://github.com/Pointcept/SegmentAnything3D/blob/main/sam3d.py) 的 `get_args` 定位预处理点云和 RGB-D 数据；入口在 CUDA 上初始化 `SamAutomaticMaskGenerator`，`get_pcd` 生成并反投影掩码，`seg_pcd` 合并邻近帧并把分组映回整场景点云，最后保存组 ID。下图仅为当前公开入口的静态映射，未安装或运行 CUDA 扩展。

```mermaid
sequenceDiagram
    participant Main as sam3d.py
    participant Scene as seg_pcd
    participant Frame as get_pcd
    participant Mask as SAM
    participant Merge as cal_2_scenes
    Main->>Mask: 载入 CUDA 检查点
    Main->>Scene: 传入场景路径与掩码生成器
    Scene->>Frame: 读取场景的 RGB-D 帧
    Frame->>Mask: 请求二维掩码
    Frame-->>Scene: 返回世界坐标、颜色和组 ID
    Scene->>Merge: 逐层合并邻近帧
    Merge-->>Scene: 返回合并分组
    Scene->>Scene: 映回完整点云并保存 .pth
```

## 局限与复现状态

本文是 Pointcept 的 2023 年 SAM3D，不是其他同名的单图三维重建工作。作者实现使用 SAM 检查点、ScanNet 输入、CUDA 及 pointops；这里只做静态核对。

## 与其他工作对比

与仅在单图运行 SAM 不同，SAM3D 以多视角 2D 分割加点云几何融合得到 3D 结果。

## 结论

评测应固定视图覆盖、投影和提示方案，不能把跨视图融合作为真值。

## 关联页面

- [FCN 全卷积网络](../methods/fcn-semantic-segmentation.md)
- [Robot Simulation Scene Generation · 机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)
- [Awesome Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Sim2Real](../concepts/sim2real.md)

## 参考来源

- [固定版本原文（PDF）](https://arxiv.org/pdf/2306.03908v1)
- [原文核对记录](../../sources/papers/primary_pai_2306_03908.md)
- [pai_awesome_2306_03908_sam-3d.md](../../sources/papers/pai_awesome_2306_03908_sam-3d.md)
- [awesome-physical-ai-union-catalog.md](../../sources/repos/awesome-physical-ai-union-catalog.md)
- [awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)

## 推荐继续阅读

- [原文摘要及版本记录](https://arxiv.org/abs/2306.03908v1)
- [FCN 全卷积网络](../methods/fcn-semantic-segmentation.md)
- [Robot Simulation Scene Generation · 机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)
