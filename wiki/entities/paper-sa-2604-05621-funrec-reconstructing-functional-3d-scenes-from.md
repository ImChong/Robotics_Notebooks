---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2027-01-02
arxiv: "2604.05621"
venue: "CVPR 2026"
summary: "Reconstructs functional 3D digital twins of indoor scenes directly from egocentric RGB-D interaction videos, discovering articulated parts and estimating kinematic parameters"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
sources:
  - ../../sources/papers/sun_awesome_ego_2604_05621_funrec-reconstructing-functional-3d-scen.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
  - ../../sources/papers/sa-2604-05621-funrec-reconstructing-functional-3d-scenes-from_arxiv_2604_05621.md
  - ../../sources/sites/sa-2604-05621-funrec-reconstructing-functional-3d-scenes-from-project.md
original:
  - ../../sources/papers/sa-2604-05621-funrec-reconstructing-functional-3d-scenes-from_arxiv_2604_05621.md
authors:
  - "Alexandros Delitzas"
  - "Chenyangguang Zhang"
  - "Alexey Gavryushin"
  - "Tommaso Di Mario"
  - "Boyang Sun"
  - "Rishabh Dabral"
  - "Leonidas Guibas"
  - "Christian Theobalt"
  - "Marc Pollefeys"
  - "Francis Engelmann"
  - "Daniel Barath"
institutions: [stanford, eth, max-planck, microsoft]
---

# FunRec

**FunRec: Reconstructing Functional 3D Scenes from Egocentric Interaction Videos** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 211/249** 篇，分组 **Human Pose & Mesh Recovery**。

> 署名核对（2027-01-02）：[arXiv:2604.05621v3 作者元数据](https://arxiv.org/abs/2604.05621v3)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2604.05621v3) 中明确匹配的已注册机构：Stanford University、ETH Zurich、Max Planck、Microsoft。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Reconstructs functional 3D digital twins of indoor scenes directly from egocentric RGB-D interaction videos, discovering articulated parts and estimating kinematic parameters

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- Reconstructs functional 3D digital twins of indoor scenes directly from egocentric RGB-D interaction videos, discovering articulated parts and estimating kinematic parameters
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["第一视角 RGB-D 交互视频"] --> B["3.1 切分为连续片段<br/>VLM 判定 静态 / 动态, 并预测 prismatic / revolute"]
    B --> S["静态片段: 仅估计相机位姿"]
    B --> C["动态片段: RoMA 对应 + 手/物体掩码过滤<br/>SupeRANSAC + 位姿图优化得到相机位姿"]
    C --> D["TAPIP3D 稀疏 3D 轨迹"]
    D --> E["关节运动聚类: 逐轨迹拟合直线/圆<br/>HDBSCAN 聚类, 选出被交互的部件"]
    E --> F["像素对齐部件分割<br/>SAM 过度分割 + SAM2 视频传播"]
    E --> G["部件位姿 + 关节参数联合优化<br/>(位姿图 + Ceres 非线性优化)"]
    F --> H["静态 / 部件 两个 TSDF 融合<br/>并估计运动范围"]
    G --> H
    H --> I["片段子图 (submap)"]
    S --> I
    I --> J["3.3 全局对齐: PREDATOR 配准 + 回环 + 位姿图优化<br/>融合为统一 TSDF"]
    J --> K["可交互的功能性 3D 数字孪生"]
```

图依据：论文 §3.1–§3.3 / Fig.2（FunREC 方法总览）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 211/249 |
| 分组 | Human Pose & Mesh Recovery |
| 出处 | CVPR 2026 |
| 论文 | <https://arxiv.org/abs/2604.05621> |

## 核心机制（归纳）

FunREC 从多交互状态图像重建带活动部件和关节的对象，可导出供仿真器读取的结构。

## 评测与指标

RealFun4D 的移动部件分割为 74.8 mIoU，重建 Chamfer 距离为 6.1 cm。第 6 节用估计关节导出 URDF 和 USD，质量与惯量可额外用视觉模型估计，未由几何基准验证。

## 与其他工作对比

同分组的项目索引见[技术地图](../overview/sun-awesome-ego-technology-map.md)。对照实验时保留各原文的任务、输入和评分口径。

## 结论

RealFun4D 验证了部件划分与重建精度，并提供关节估计的评测。

- 用移动部件分割与 Chamfer 距离同时检查重建。
- 导入仿真后单独检查关节轴、限位和物理属性。
- 跟踪作者项目页的代码发布状态。

## 原文核对

通读正文第 1–7 节、表 1–3 和图 1–7。

[论文 PDF](https://arxiv.org/pdf/2604.05621v2) · [原文归档](../../sources/papers/sa-2604-05621-funrec-reconstructing-functional-3d-scenes-from_arxiv_2604_05621.md)

## 源码运行时序图

**待核对**。作者项目页仍以 Code (soon) 标注代码。可复核论文和演示，尚无公开可定位的重建运行入口。

> 核对依据（2026-12-09）：<https://functionalscenes.github.io/>、<https://arxiv.org/abs/2604.05621v2>。

## 工程实践

验收交互件时分别检查关节轴、可动范围、几何误差与模拟惯量。源数据只提供录制中观测到的活动区间。

## 常见误区与局限

关节几何的评测可约束可动性，仿真器中的质量、惯量与接触仍需另外校验。

## 关联页面

- [Real2Sim2Real纵深路线](../../roadmap/depth-real2sim.md) · 对应 Stage 2。
- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [原文归档](../../sources/papers/sa-2604-05621-funrec-reconstructing-functional-3d-scenes-from_arxiv_2604_05621.md)
- [官方项目页核对](../../sources/sites/sa-2604-05621-funrec-reconstructing-functional-3d-scenes-from-project.md)
- [`sources/papers/sun_awesome_ego_2604_05621_funrec-reconstructing-functional-3d-scen.md`](../../sources/papers/sun_awesome_ego_2604_05621_funrec-reconstructing-functional-3d-scen.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2604.05621>
- [arXiv PDF](https://arxiv.org/pdf/2604.05621)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3（问题形式化、3.1 片段构建、3.2 动态片段重建、3.3 全局片段对齐）、§4 数据采集开头

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2604.05621)
