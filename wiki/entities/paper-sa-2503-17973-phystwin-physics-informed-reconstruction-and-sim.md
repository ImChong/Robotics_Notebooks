---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2503.17973"
venue: "arXiv 2025"
code: https://github.com/Jianghanxiao/PhysTwin
summary: "Physics-informed reconstruction and simulation of deformable objects from videos."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2503_17973_phystwin-physics-informed-reconstruction.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2503_17973_phystwin-physics-informed-reconstruction.md
authors:
  - "Hanxiao Jiang"
  - "Hao-Yu Hsu"
  - "Kaifeng Zhang"
  - "Hsin-Ni Yu"
  - "Shenlong Wang"
  - "Yunzhu Li"
---

# PhysTwin

**PhysTwin: Physics-Informed Reconstruction and Simulation of Deformable Objects from Videos** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 320/571** 篇，分组 **812 Manipulation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2503.17973v1 作者元数据](https://arxiv.org/abs/2503.17973v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Physics-informed reconstruction and simulation of deformable objects from videos.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Physics-informed reconstruction and simulation of deformable objects from videos.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  IN["输入：3 路 RGBD 交互视频"] --> OBS["Grounded-SAM2 分割 + CoTracker3 跟踪：深度反投影得局部 3D 点云与 3D 跟踪伪真值"]
  IN --> GEN["超分增强后的单张 RGB → TRELLIS 生成完整 mesh"]
  GEN --> REG["配准：SuperGlue 2D 匹配 + PnP → 尺度与平移 → ARAP 非刚性 → ray-casting 对齐"]
  OBS --> CTRL["控制点：手部 mask 跟踪 + 最远点采样"]
  REG --> SM["Spring-Mass 模型：最近邻连接弹簧，控制点连接物体点"]
  CTRL --> SM
  SM --> ZO["稀疏阶段：均匀刚度，零阶采样优化拓扑与物理参数"]
  ZO --> FO["稠密阶段：可微 spring-mass 模拟器一阶梯度下降，优化稠密弹簧刚度与碰撞参数"]
  OBS --> LOSS["代价：单向 Chamfer 几何项 + 3D 跟踪运动项"]
  LOSS --> ZO
  LOSS --> FO
  FO --> GS["阶段二外观优化：首帧静态各向同性 3D Gaussians，L1 + D-SSIM"]
  GS --> LBS["线性混合蒙皮 LBS：按邻近质点运动更新 Gaussians"]
  LBS --> OUT["PhysTwin：实时交互模拟与模型预测式机器人规划"]
```

图依据：论文 §4.1–§4.3、§5.3。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 320/571 |
| 分组 | 812 Manipulation |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2503.17973> |
| 代码/项目 | <https://github.com/Jianghanxiao/PhysTwin> |

## 核心机制（归纳）

### 策展导读要点

Physics-informed reconstruction and simulation of deformable objects from videos.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2503.17973) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **812 Manipulation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「PhysTwin」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **812 Manipulation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **多阶段物理参数反演与 Gaussian 重建**：官方仓（`Jianghanxiao/PhysTwin @ 81c7187`）采用清晰的多脚本串行流水线：`process_data.py`（SAM/GroundingDINO 分割与点追踪）→ `script_optimize.py`（`optimize_cma.py` CMA-ES 粗辨识）→ `script_train.py`（`train_warp.py` 可微 Warp 弹簧-质点精细拟合）→ `gs_train.py` / `gs_run_simulate.sh`（`gs_render_dynamics.py` 高斯形变驱动渲染）。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant Data as process_data.py (data_process/*)
    participant CMAOpt as script_optimize.py -> optimize_cma.py
    participant Warp as script_train.py -> train_warp.py (qqtt)
    participant GS as gs_train.py & gs_render_dynamics.py

    Note over Data,GS: 依据 Jianghanxiao/PhysTwin @ 81c7187
    Data->>CMAOpt: 提取掩码、稠密点追踪与训练集时间切片 split.json
    CMAOpt->>Warp: CMA-ES 输出物理弹性/阻尼初值供 Warp 可微仿真精细反演
    Warp-->>GS: 导出标定后的弹簧-质点物理数字孪生参数
    GS->>GS: gs_train 绑定 3D 高斯并在新力/动作下实时动态渲染评估
```

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2503_17973_phystwin-physics-informed-reconstruction.md`](../../sources/papers/sun_awesome_wm_2503_17973_phystwin-physics-informed-reconstruction.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2503.17973>
- [arXiv PDF](https://arxiv.org/pdf/2503.17973)：已通读方法部分（实验与附录以略读为准）：§4（4.1–4.3）、§5.3（应用）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2503.17973)
