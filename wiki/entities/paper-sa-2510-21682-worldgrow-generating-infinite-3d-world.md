---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2510.21682"
venue: "arXiv 2025"
code: https://github.com/world-grow/WorldGrow
summary: "Generates infinite 3D worlds."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2510_21682_worldgrow-generating-infinite-3d-world.md
sources:
  - ../../sources/papers/sun_awesome_wm_2510_21682_worldgrow-generating-infinite-3d-world.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# WorldGrow

**WorldGrow: Generating Infinite 3D World** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 106/571** 篇，分组 **43 3D & 4D World Models General Purpose**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Generates infinite 3D worlds.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Generates infinite 3D worlds.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["3D-FRONT 场景网格"] --> B["场景切块：Blender 布尔交集，得到 coarse 与 fine 两套 block 数据"]
    B --> C["Scene-friendly SLAT：遮挡感知特征聚合，并在场景块上重训解码器 D"]
    C --> D["训练 3D block inpainting：输入为噪声潜变量、掩码、已知区域，粗模型 Gs-c，细模型 Gs-f 与 Gl-f"]
    D --> E["种子块（vanilla TRELLIS 采样或全掩码 inpainting）"]
    E --> F["粗结构：Gs-c 逐块向 +X / +Y 扩展，复用邻块重叠区作上下文"]
    F --> G["细结构：上采样粗结构，SDEdit 式加噪后由 Gs-f 去噪精化"]
    G --> H["外观：Gl-f 逐块 latent inpainting 生成 SLAT"]
    H --> I["重训的解码器 D 解码，得到可渲染的无限 3D 世界"]
```

图依据：论文 §4.2 Data Curation、§4.3 Scene-friendly SLAT、§4.4 3D Block Inpainting、§4.5 Infinite Scene Generation / Fig.2、Fig.4。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 106/571 |
| 分组 | 43 3D & 4D World Models General Purpose |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2510.21682> |
| 代码/项目 | <https://github.com/world-grow/WorldGrow> |

## 核心机制（归纳）

### 策展导读要点

Generates infinite 3D worlds.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2510.21682) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **43 3D & 4D World Models General Purpose** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「WorldGrow」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **43 3D & 4D World Models General Purpose**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`world-grow/WorldGrow@1f2ac49`）：** 仓内含 95 个源码/配置条目，关键入口为 `setup.sh`。

### 源码运行时序图

已浅克隆并核查官方仓库 `world-grow/WorldGrow@1f2ac49`（95 个源码/配置条目；入口文件：`setup.sh`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "setup.sh"
    participant Runner as "Model & Rollout Runtime"
    participant Repo as "world-grow/WorldGrow Core"
    User->>Entry: 启动执行（bash git clone --recurse-submodules https://github.com/world-gro）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Entry->>Repo: 执行核心循环（模型前向 / 状态预测 / 优化）
    Repo-->>User: 输出运行日志、权重检查点或评测结果
```

图依据：仓库 `world-grow/WorldGrow`（commit `1f2ac49`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2510_21682_worldgrow-generating-infinite-3d-world.md`](../../sources/papers/sun_awesome_wm_2510_21682_worldgrow-generating-infinite-3d-world.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2510.21682>
- [arXiv PDF](https://arxiv.org/pdf/2510.21682)：已通读方法部分（实验与附录以略读为准）：§1 Introduction、§3 Preliminary: TRELLIS、§4 Method（4.1–4.5）、§5.1 实验设置；实验结果与附录未细读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2510.21682)
