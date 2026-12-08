---
type: entity
tags: [paper, humanoid-paper-notebooks, humanoid-perception]
status: complete
updated: 2026-12-07
arxiv: "2507.20217"
related:
  - ../overview/paper-notebook-category-08-navigation.md
  - ../overview/humanoid-paper-notebooks-index.md
  - ./paper-occanyscene.md
  - ./paper-adaocc.md
sources:
  - ../../sources/papers/humanoid_pnb_humanoid-occupancy.md
  - ../../sources/repos/humanoid-occupancy.md
summary: "人形技术快速演进，厂商推出各式异构视觉感知模块。在各种感知范式里，基于占据（occupancy）的表示被广泛认为特别适合人形——它同时提供丰富的语义与 3D 几何信息。本文提出 Humanoid Occupancy：一个通用的多模态占据感知系统，整合软硬件组件、数据采集设备与专用标注流水线。框架用多模态融合生成栅格化占据输出，编码占据状态 + 语义标签，从而为任务规划与导航等下游任务提供整体环境理解。针对人形特有挑战，克服运动学干扰与遮挡、建立有效传感器布局策略；并构建首个面向人形的全景占据数据集。网络融合多模态特征与时序信息以保证鲁棒感知，为标准化通用视觉模块奠定基础。"
original:
  - ../../sources/papers/humanoid_pnb_humanoid-occupancy.md
---

# Humanoid Occupancy

**Humanoid Occupancy: Enabling A Generalized Multimodal Occupancy Perception System on Humanoid Robots** 收录于 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)（分类：08_Navigation），深读笔记已完成。本页是 **笔记摘要**：要点编译自深读笔记，细节以笔记原文与论文 PDF 为准。

## 一句话定义

人形技术快速演进，厂商推出各式异构视觉感知模块。在各种感知范式里，基于占据（occupancy）的表示被广泛认为特别适合人形——它同时提供丰富的语义与 3D 几何信息。本文提出 Humanoid Occupancy：一个通用的多模态占据感知系统，整合软硬件组件、数据采集设备与专用标注流水线。框架用多模态融合生成栅格化占据输出，编码占据状态 + 语义标签，从而为任务规划与导航等下游任务提供整体环境理解。针对人形特有挑战，克服运动学干扰与遮挡、建立有效传感器布局策略；并构建首个面向人形的全景占据数据集。网络融合多模态特征与时序信息以保证鲁棒感知，为标准化通用视觉模块奠定基础。

## 英文缩写速查

| 缩写 | 含义 |
|---|---|
| Occupancy | 占据栅格，3D 空间被占据/语义的表示 |
| Multimodal Fusion | 多模态融合，多传感器信息整合 |
| Panoramic | 全景，环视覆盖 |
| Kinematic Interference | 运动学干扰，机体自身运动/遮挡影响感知 |
| Sensor Layout | 传感器布局策略 |
| Temporal Integration | 时序信息整合 |

## 为什么重要

- 克服**运动学干扰与遮挡**；
- 设计**有效传感器布局策略**（针对人形结构）。 S["📷🔦 多模态传感<br/>(布局应对干扰/遮挡)"] --> F subgraph F["多模态 + 时序融合网络"] G["栅格占据 + 语义标签"] end F --> DATA["首个人形全景占据数据集"] F --> OUT["🤖 整体环境理解<br/>→ 任务规划 / 导航"] style F fill:#e8f4fd,stroke:#1f78b4,color:#0b3954 style OUT fill:#fde8e8,stroke:#c0392b,color:#641e16

## 流程总览

```mermaid
flowchart TD
  subgraph HW["数据采集（§3.2）"]
    S["传感器：6 路 RGB 相机 + 40 线 360 度 LiDAR<br/>装于头部，Tienkung 人形"] --> W["可穿戴采集设备<br/>同配置，采集者约 160 cm，加颈部稳定器"]
  end
  subgraph ANN["标注与占据真值（§3.3）"]
    W --> BB["动态目标 3D 框标注<br/>行人 / 骑行者 / 车辆"]
    W --> SEG["去除动态目标，多帧静态点云叠加，逐点语义标注"]
    BB --> MERGE["静态背景对齐到逐帧 ego 系，按位姿拼入动态前景"]
    SEG --> MERGE
    MERGE --> VOX["体素化得到占据真值（语义 + 占据）"]
  end
  subgraph NET["多模态融合网络（§3.4）"]
    IMG["6 路相机图像"] --> CE["共享 CNN backbone 图像编码（不去畸变）"]
    PC["LiDAR 点云"] --> LE["PointPillar 编码，得到 LiDAR BEV 特征"]
    LE -- "query" --> XA["LiDAR 到相机 cross-attention（Deformable Attention，畸变投影采样）"]
    CE -- "key / value" --> XA
    XA --> TF["历史 BEV 特征队列：ego-motion 对齐后与当前帧沿通道拼接"]
    TF --> BE["BEV encoder：ResNet + FPN"]
    BE --> HD["预测头（FlashOcc 式）：通道拆为高度 bin，3D 卷积"]
    HD --> OUT["3D 语义占据栅格"]
  end
  VOX -. "监督：focal + Lovasz-softmax + affinity 损失" .-> OUT
```

图依据：论文 §3.2–§3.4 / Fig.3、Fig.5。

## 解决什么问题

人形感知模块**异构、碎片化**，而**占据表示**适合人形（语义 + 几何兼备）。但要在人形上做好占据感知面临： - **运动学干扰与遮挡**（机体运动、肢体遮挡）； - **传感器布局**难（人形结构特殊）； - **缺乏人形专用数据集**。

论文要：一个**通用、多模态、软硬一体**的人形占据感知系统 + 配套数据集。

## 核心机制

1. **通用多模态占据感知系统**：软硬一体 + 标注流水线，输出占据 + 语义栅格；
2. **应对人形特有挑战**：克服运动学干扰/遮挡、设计传感器布局；
3. **首个人形全景占据数据集**：基准与资源；
4. **多模态 + 时序融合网络**：鲁棒环境理解，服务规划与导航。

方法拆解（深读笔记小节）：软硬一体的占据感知系统；应对人形特有挑战；首个人形全景占据数据集；网络：多模态 + 时序融合；🧭 整体流程（mermaid）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 08_Navigation |
| 深读笔记 | <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/08_Navigation/Humanoid_Occupancy__Generalized_Multimodal_Occupancy_Perception_System/Humanoid_Occupancy__Generalized_Multimodal_Occupancy_Perception_System.html> |
| arXiv | <https://arxiv.org/abs/2507.20217> |
| 作者 | Wei Cui、Haoyu Wang、Wenkang Qin、Yijie Guo、Gang Han 等（22 位作者） |
| 发表 | 2025 年 7 月 |
| 笔记阅读日期 | 2026-06-21 |

## 实验与评测

- **原文 §4：** 180 个训练片段、20 个验证片段，每个 200 帧。在模态消融中，多模态为 55.73 mIoU，仅相机为 50.37，仅 LiDAR 为 48.61。
- **时序消融：** 一个历史帧与当前帧融合表现最佳。增加历史帧会积累位姿误差。

## 结论

**这篇的重点不是又一个更强的占据网络，而是把占据感知在人形上做成「软硬件 + 采集设备 + 标注流水线 + 数据集」的整套可复用系统，用来对抗厂商感知模块的异构碎片化。**

- 选**占据（occupancy）**表示的理由很实际：它同时给出语义与 3D 几何，正好是任务规划与导航所需的"整体环境理解"形式。
- 人形特有的难点被单独当作设计对象处理——**运动学干扰与肢体遮挡**，靠传感器布局策略去缓解，而不是单纯堆网络容量。
- 网络侧真正起作用的是**多模态融合 + 时序整合**：用时间上的冗余换取单帧被遮挡时的鲁棒性。
- **首个面向人形的全景占据数据集**是最可复用的产出，也是"标准化通用视觉模块"这一更大目标的第一块砖。
- 边界在于本页只到清单索引：具体精度、消融与实机表现均以深读笔记与论文 PDF 为准，不要把系统性主张读成已验证的性能承诺。

## 与其他页面的关系

- 分类父节点：[paper-notebook-category-08-navigation](../overview/paper-notebook-category-08-navigation.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)
- 跨室内外视觉占据对照：[OccAnyScene](./paper-occanyscene.md) — 像素视锥高斯统一房间/街道协议；不解决人形自遮挡与传感器布局

- [AdaOcc](./paper-adaocc.md) — 稀疏语义点与可调计算预算的具身占据预测。

## 源码运行时序图

**不适用**。Humanoid Occupancy 官方仓的 Getting Started 仍为 Coming Soon，未开放该多模态模型的运行入口。

> 核对依据（2026-12-07）：[`Open-X-Humanoid/Humanoid-Occupancy@c5388d81`](https://github.com/Open-X-Humanoid/Humanoid-Occupancy/tree/c5388d81373483959d50ac1695b7533a40ee7cd2) 的 [`README.md`](https://github.com/Open-X-Humanoid/Humanoid-Occupancy/blob/c5388d81373483959d50ac1695b7533a40ee7cd2/README.md)。

## 工程实践

保留相机与 LiDAR 外参、时间同步及自运动坐标系。当前公开仓可查系统说明，运行入口仍待发布。

## 局限

论文结果依赖其传感器布置和采集协议。不同身体遮挡或安装高度需要重新校验覆盖和标定。

## 关联页面

- [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)：了解采集、同步与数据质量检查。
- [视觉表征学习](../methods/visual-representation-learning.md)：对照图像特征与下游视觉任务。

## 参考来源

- [Humanoid-Occupancy 源码归档](../../sources/repos/humanoid-occupancy.md)（<https://github.com/Open-X-Humanoid/Humanoid-Occupancy>）

- [humanoid_pnb_humanoid-occupancy.md](../../sources/papers/humanoid_pnb_humanoid-occupancy.md)
- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/08_Navigation/Humanoid_Occupancy__Generalized_Multimodal_Occupancy_Perception_System/Humanoid_Occupancy__Generalized_Multimodal_Occupancy_Perception_System.html>
- 论文：<https://arxiv.org/abs/2507.20217>
- [arXiv PDF](https://arxiv.org/pdf/2507.20217)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3 Humanoid Occupancy（§3.1 系统概览、§3.2 传感器布局与数据采集、§3.3 标注流水线、§3.4 多模态融合网络）、§4 实验（略读）

## 推荐继续阅读

- [机器人论文阅读笔记：Humanoid Occupancy](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/08_Navigation/Humanoid_Occupancy__Generalized_Multimodal_Occupancy_Perception_System/Humanoid_Occupancy__Generalized_Multimodal_Occupancy_Perception_System.html)
