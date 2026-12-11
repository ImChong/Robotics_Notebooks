---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2505.22421"
venue: "arXiv 2025"
code: https://github.com/antonioo-c/GeoDrive
summary: "3D geometry-informed driving world model with precise action control."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2505_22421_geodrive-3d-geometry-informed-driving-wo.md
sources:
  - ../../sources/papers/sun_awesome_wm_2505_22421_geodrive-3d-geometry-informed-driving-wo.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# GeoDrive

**GeoDrive: 3D Geometry-Informed Driving World Model with Precise Action Control** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 439/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

3D geometry-informed driving world model with precise action control.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- 3D geometry-informed driving world model with precise action control.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["参考图 I_0 + 自车轨迹 C_t = (R_t, T_t, f_t)"] --> B["MonST3R 稠密立体模型<br/>推理时复制参考图满足跨视图匹配<br/>输出逐像素 3D 坐标 + 置信度 D_t"]
    B --> C["按置信度阈值 τ 过滤<br/>得到首帧彩色点云 P_0 作几何骨架"]
    C --> D["沿用户相机轨迹投影渲染<br/>刚体变换 + 透视投影 + z-buffer 处理遮挡"]
    E["移动车辆 2D 框序列<br/>训练必需, 推理可选"] --> F["Dynamic Editing<br/>静态背景 + 调整车辆位置, 渲染出动态视频"]
    D --> F
    F --> G["VAE 编码得渲染潜变量 z_R"]
    N["噪声潜变量 z_t"] --> H["轻量 condition encoder (可训练)<br/>输入 [z_t, z_R]"]
    G --> H
    H -->|"零初始化线性层 W<br/>特征逐层融合"| I["冻结的 DiT 视频扩散骨干"]
    N --> I
    I --> J["冻结 VAE 解码器 D"]
    J --> K["沿给定轨迹的逼真未来视频"]
```

图依据：论文 §3.1 Extracting 3D Representations、§3.2 Rendering 3D Videos with Dynamic Editing、§3.3 Dual-Branch Control / Fig.2–3。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 439/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2505.22421> |
| 代码/项目 | <https://github.com/antonioo-c/GeoDrive> |

## 核心机制（归纳）

### 策展导读要点

3D geometry-informed driving world model with precise action control.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2505.22421) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「GeoDrive」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：官方仓库 `antonioo-c/GeoDrive`（commit `9254cba`）经核查仅为 README/占位或空仓库（`code_file_count=0`），暂无可执行训练或推理脚本。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2505_22421_geodrive-3d-geometry-informed-driving-wo.md`](../../sources/papers/sun_awesome_wm_2505_22421_geodrive-3d-geometry-informed-driving-wo.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2505.22421>
- [arXiv PDF](https://arxiv.org/pdf/2505.22421)：已通读方法部分（实验与附录以略读为准）：§3 Methodology（§3.1–3.3）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2505.22421)
