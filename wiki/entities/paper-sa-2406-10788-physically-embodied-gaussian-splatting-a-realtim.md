---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2406.10788"
venue: "arXiv 2024"
summary: "A dual Gaussian‑Particle representation that models the physical world while supporting future state prediction and online observation correction."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2406_10788_physically-embodied-gaussian-splatting-a.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2406_10788_physically-embodied-gaussian-splatting-a.md
authors:
  - "Jad Abou-Chakra"
  - "Krishan Rana"
  - "Feras Dayoub"
  - "Niko Sünderhauf"
---

# Physically Embodied Gaussian Splatting

**Physically Embodied Gaussian Splatting: A Realtime Correctable World Model for Robotics** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 029/571** 篇，分组 **112 Differentiable Physics Engines & Neural Simulators**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2406.10788v1 作者元数据](https://arxiv.org/abs/2406.10788v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

A dual Gaussian‑Particle representation that models the physical world while supporting future state prediction and online observation correction.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- A dual Gaussian‑Particle representation that models the physical world while supporting future state prediction and online observation correction.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph INIT["初始化 §3.1"]
        A["RGBD 数据 + 实例掩码"] --> B["包围盒内填充球形 Gaussian<br/>剪枝掩码外的 Gaussian"]
        B --> C["优化 Gaussian<br/>碰撞/地面约束 + 光度与分割重建损失"]
        C --> D["在剩余 Gaussian 位置生成粒子<br/>同物体粒子加形状匹配约束"]
        D --> E["继续优化并致密化 Gaussian<br/>每个 Gaussian 与最近粒子建立 bond"]
    end
    subgraph ONL["在线预测与校正 §3.2 约 30 Hz"]
        F["获取最新图像与机器人关节"] --> G["预测<br/>机器人粒子取正运动学位置<br/>1 步 PBD 物理 Gaussian 随粒子移动"]
        G --> H["校正<br/>多相机渲染对比图像<br/>RGB 损失 5 步 Adam 优化 Gaussian"]
        H --> I["由 Gaussian 位移计算视觉力"]
        I --> J["Gaussian 复位 视觉力加到粒子<br/>由 PBD 求解"]
        J --> F
    end
    E --> F
```

图依据：论文 §3.1–§3.2 / Fig.2、Fig.3（背景仅用 Gaussian 建模、机器人用已知网格建模，图中从略）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 029/571 |
| 分组 | 112 Differentiable Physics Engines & Neural Simulators |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2406.10788> |

## 核心机制（归纳）

### 策展导读要点

A dual Gaussian‑Particle representation that models the physical world while supporting future state prediction and online observation correction.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2406.10788) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **112 Differentiable Physics Engines & Neural Simulators** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Physically Embodied Gaussian Splatting」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **112 Differentiable Physics Engines & Neural Simulators**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **粒子—Gaussian 实时视觉修正约束**：依据 `arXiv:2406.10788`，该工作将 XPBD 粒子与 3D 高斯粒子双向耦合形成实时可修正物理世界模型，面向桌面操作依赖较强物理先验与实时多视角渲染纠偏；清单未附带公开源码仓库。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2406.10788` 的论文实体节点，清单元数据未提供可运行官方源码仓库，无代码调用入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2406_10788_physically-embodied-gaussian-splatting-a.md`](../../sources/papers/sun_awesome_wm_2406_10788_physically-embodied-gaussian-splatting-a.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2406.10788>
- [arXiv PDF](https://arxiv.org/pdf/2406.10788)：已通读方法部分（实验与附录以略读为准）：§1 贡献与概览、§2 预备知识（PBD、Gaussian splatting）、§3.1 初始化、§3.2 在线预测与校正；实验与附录以略读/未读为准


## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2406.10788)
