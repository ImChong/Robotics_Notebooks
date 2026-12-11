---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2505.19386"
venue: "arXiv 2025"
code: https://github.com/brown-palm/force-prompting
summary: "Video generation models can learn and generalize physics-based control signals."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2505_19386_force-prompting-video-generation-models.md
sources:
  - ../../sources/papers/sun_awesome_wm_2505_19386_force-prompting-video-generation-models.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# Force Prompting

**Force Prompting: Video Generation Models Can Learn and Generalize Physics-based Control Signals** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 158/571** 篇，分组 **51 General Interactive Frameworks**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Video generation models can learn and generalize physics-based control signals.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Video generation models can learn and generalize physics-based control signals.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  A["合成训练数据：Blender 风吹旗帜 15k + 球被推动 12k + PhysDreamer 康乃馨被戳 11k"] --> B["力编码为控制张量 π̃<br/>全局风力：F 与 θ 编成 cos/sin 通道<br/>局部点力：高斯斑块从 (x,y) 沿 θ 匀速移动"]
  I["初始帧 φ + 文本提示 τ"] --> M["CogVideoX-5B-I2V 视频生成模型（基座层冻结）"]
  B --> C["ControlNet：复制前 6 层 transformer 微调<br/>降采样 / 编码 / 时间压缩后经 zero conv 并入隐状态"]
  C --> M
  M --> V["输出 49 帧、8 fps 视频 v"]
```

图依据：论文 §3 / §3.1 / §3.2 / §3.3（Fig.2 力控制信号可视化）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 158/571 |
| 分组 | 51 General Interactive Frameworks |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2505.19386> |
| 代码/项目 | <https://github.com/brown-palm/force-prompting> |

## 核心机制（归纳）

### 策展导读要点

Video generation models can learn and generalize physics-based control signals.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2505.19386) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **51 General Interactive Frameworks** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Force Prompting」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **51 General Interactive Frameworks**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`brown-palm/force-prompting@ef3d0f8`）：** 仓内含 42 个源码/配置条目，关键入口为 `scripts/build_synthetic_datasets/poke_model_rolling_balls/generate_csv_for_plants_and_balls_from_dir.py`, `scripts/build_synthetic_datasets/wind_model_waving_flags/generate_csv_from_dir.py`, `scripts/inference_1_gpu.sh`。

### 源码运行时序图

已浅克隆并核查官方仓库 `brown-palm/force-prompting@ef3d0f8`（42 个源码/配置条目；入口文件：`scripts/build_synthetic_datasets/poke_model_rolling_balls/generate_csv_for_plants_and_balls_from_dir.py`, `scripts/build_synthetic_datasets/wind_model_waving_flags/generate_csv_from_dir.py`, `scripts/inference_1_gpu.sh`, `scripts/test_dataset_preprocessing/point_force/app_dataset_preprocessing.py`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "scripts/train_4_gpu.sh"
    participant Runner as "scripts/build_synthetic_datasets/poke_model_rolling_balls/genera"
    participant Repo as "brown-palm/force-prompting Core"
    User->>Entry: 启动执行（bash CONDA_ENV_DIR=${PWD}/conda-env）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Repo-->>Entry: 输出训练权重 / 运行状态或配置环境
    User->>Runner: 调用下游脚本（scripts/build_synthetic_datasets/poke_model_rolling_balls/genera）
    Runner->>Repo: 执行前向预测 / 推理采样 / 评测指标计算
    Repo-->>User: 返回评估结果或生成序列输出
```

图依据：仓库 `brown-palm/force-prompting`（commit `ef3d0f8`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2505_19386_force-prompting-video-generation-models.md`](../../sources/papers/sun_awesome_wm_2505_19386_force-prompting-video-generation-models.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2505.19386>
- [arXiv PDF](https://arxiv.org/pdf/2505.19386)：已通读方法部分（实验与附录以略读为准）：§1 Introduction、§3 Method（3.1 合成数据、3.2 力编码、3.3 架构与训练）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2505.19386)
