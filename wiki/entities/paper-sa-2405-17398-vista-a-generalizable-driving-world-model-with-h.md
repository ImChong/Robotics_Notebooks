---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2405.17398"
venue: "arXiv 2024"
code: https://github.com/OpenDriveLab/Vista
summary: "Generalizable driving world model with high fidelity and versatile controllability."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2405_17398_vista-a-generalizable-driving-world-mode.md
sources:
  - ../../sources/papers/sun_awesome_wm_2405_17398_vista-a-generalizable-driving-world-mode.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# Vista

**Vista: A Generalizable Driving World Model with High Fidelity and Versatile Controllability** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 494/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Generalizable driving world model with high fidelity and versatile controllability.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Generalizable driving world model with high fidelity and versatile controllability.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  subgraph P1["阶段一：高保真未来预测"]
    A["初始帧 + 至多 3 帧动态先验"] --> B["潜变量替换：干净 latent 替换对应噪声 latent"]
    B --> C["SVD 改造的 UNet 去噪器"]
    C --> D["损失：Ldiffusion + λ1·Ldynamics + λ2·Lstructure"]
  end
  subgraph P2["阶段二：动作可控性"]
    E["多模态动作：角度/速度、轨迹、指令、目标点"] --> F["Fourier embedding 拼接"]
    F --> G["零初始化投影 + cross-attention"]
    H["冻结 UNet + LoRA（低分辨率训练后高分辨率微调）"] --> G
    I["OpenDV-YouTube + nuScenes 协同训练"] --> G
  end
  D --> E
  G --> J["自回归 rollout：取上一段末 3 帧作新先验"]
  J --> K["多次采样的条件方差 → 奖励 R(c, a)"]
```

图依据：论文 §3.1 / §3.2 / §3.3 / Fig.3

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 494/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2405.17398> |
| 代码/项目 | <https://github.com/OpenDriveLab/Vista> |

## 核心机制（归纳）

### 策展导读要点

Generalizable driving world model with high fidelity and versatile controllability.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2405.17398) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Vista」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`OpenDriveLab/Vista@cc9821b`）：** 仓内含 40 个源码/配置条目，关键入口为 `sample.py`, `sample_utils.py`, `train.py`。

### 源码运行时序图

已浅克隆并核查官方仓库 `OpenDriveLab/Vista@cc9821b`（40 个源码/配置条目；入口文件：`sample.py`, `sample_utils.py`, `train.py`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "train.py (default_trainer_args, get_parser, get_checkpoint_name)"
    participant Runner as "sample.py (parse_args, get_sample, load_img)"
    participant Repo as "OpenDriveLab/Vista Core"
    User->>Entry: 启动执行（python train.py）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Repo-->>Entry: 输出训练权重 / 运行状态或配置环境
    User->>Runner: 调用下游脚本（sample.py）
    Runner->>Repo: 执行前向预测 / 推理采样 / 评测指标计算
    Repo-->>User: 返回评估结果或生成序列输出
```

图依据：仓库 `OpenDriveLab/Vista`（commit `cc9821b`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2405_17398_vista-a-generalizable-driving-world-mode.md`](../../sources/papers/sun_awesome_wm_2405_17398_vista-a-generalizable-driving-world-mode.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2405.17398>
- [arXiv PDF](https://arxiv.org/pdf/2405.17398)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3.1–§3.3 方法

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2405.17398)
