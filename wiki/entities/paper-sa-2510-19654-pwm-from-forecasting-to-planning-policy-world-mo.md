---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2510.19654"
venue: "arXiv 2025"
code: https://github.com/6550Zhao/Policy-World-Model
summary: "Policy world model for collaborative state-action prediction."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2510_19654_pwm-from-forecasting-to-planning-policy.md
sources:
  - ../../sources/papers/sun_awesome_wm_2510_19654_pwm-from-forecasting-to-planning-policy.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# PWM: Policy World Model for State-Action Prediction（arXiv:2510.19654）

**PWM: From Forecasting to Planning – Policy World Model for Collaborative State-Action Prediction** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 471/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Policy world model for collaborative state-action prediction.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Policy world model for collaborative state-action prediction.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["视频片段 I_1:N"] --> B["Dual-branch Image Tokenizer<br/>高分辨率分支 Q_h（冻结，输入首帧 I_1）→ Z_1<br/>低分辨率分支 Q_l（可训练）→ 压缩 token D_t，每帧 28 个"]
    B -->|"Fe / Fd 经 cross-attention 引导低分辨率分支"| C["{Z_1, D_1:N} 视频 token"]
    C --> D["阶段一：Action-free 视频预训练<br/>Next-frame 并行自回归，帧内双向注意力<br/>Dynamic Focal Loss 加权动态 token"]
    D --> E["阶段二：端到端规划微调<br/>输入：历史帧 token D_1:t + 导航指令/Ego Status E_t"]
    E --> F["自回归预测场景文本 token X_t<br/>与未来帧 token D_t+1:t+n（Forecasting）"]
    F --> G["m 个可学习 Action Query<br/>与预测的文本/未来帧特征交互"]
    G --> H["轻量 Action Head 解码<br/>轨迹坐标 A_1:m"]
```

图依据：论文 §3 / Fig.2、Fig.3

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 471/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2510.19654> |
| 代码/项目 | <https://github.com/6550Zhao/Policy-World-Model> |

## 核心机制（归纳）

### 策展导读要点

Policy world model for collaborative state-action prediction.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2510.19654) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「PWM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`6550Zhao/Policy-World-Model@c67e4b9`）：** 仓内含 1015 个源码/配置条目，关键入口为 `models/clip_encoder.py`, `models/training_utils.py`, `navsim/planning/script/run_create_submission_pickle.py`。

### 源码运行时序图

已浅克隆并核查官方仓库 `6550Zhao/Policy-World-Model@c67e4b9`（1015 个源码/配置条目；入口文件：`models/clip_encoder.py`, `models/training_utils.py`, `navsim/planning/script/run_create_submission_pickle.py`, `navsim/planning/script/run_dataset_caching.py`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "models/training_utils.py (enable_full_determinism, set_seed, EMA"
    participant Runner as "nuplan/cli/test/test_nuplan_cli.py"
    participant Repo as "6550Zhao/Policy-World-Model Core"
    User->>Entry: 启动执行（bash scripts/finetune/nuscenes/run_sft_nusc_no_ego_baseline.sh）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Repo-->>Entry: 输出训练权重 / 运行状态或配置环境
    User->>Runner: 调用下游脚本（nuplan/cli/test/test_nuplan_cli.py）
    Runner->>Repo: 执行前向预测 / 推理采样 / 评测指标计算
    Repo-->>User: 返回评估结果或生成序列输出
```

图依据：仓库 `6550Zhao/Policy-World-Model`（commit `c67e4b9`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2510_19654_pwm-from-forecasting-to-planning-policy.md`](../../sources/papers/sun_awesome_wm_2510_19654_pwm-from-forecasting-to-planning-policy.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2510.19654>
- [arXiv PDF](https://arxiv.org/pdf/2510.19654)：已通读方法部分（实验与附录以略读为准）：§3 Method（§3.1 Image Tokenizer、§3.2 Policy World Model）、Fig.2–3

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2510.19654)
