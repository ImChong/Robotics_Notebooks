---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2505.10075"
venue: "arXiv 2025"
code: https://github.com/sharinka0715/FlowDreamer/
summary: "RGB-D world model with flow-based motion representations for robot manipulation."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2505_10075_flowdreamer-a-rgb-d-world-model-with-flo.md
sources:
  - ../../sources/papers/sun_awesome_wm_2505_10075_flowdreamer-a-rgb-d-world-model-with-flo.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# FlowDreamer

**FlowDreamer: A RGB-D World Model with Flow-based Motion Representations for Robot Manipulation** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 297/571** 篇，分组 **812 Manipulation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

RGB-D world model with flow-based motion representations for robot manipulation.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- RGB-D world model with flow-based motion representations for robot manipulation.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart LR
    A["当前 RGB-D 观测 (I_t, D_t) + 机器人动作 a_t"] --> B["阶段 1：动力学预测模块（条件 U-Net，动作经 cross-attention）"]
    B --> C["预测 3D scene flow f_t→t+1（L_flow：MSE）"]
    A --> D["VAE 编码 I_t 得 z_t"]
    A --> E["卷积下采样 D_t 与 scene flow 得 c_t"]
    C --> E
    D --> F["阶段 2：Stable Diffusion 微调的去噪 U-Net（拼接 z_t、c_t，条件 a_t）"]
    E --> F
    F --> G["VAE 解码得下一帧 RGB I_t+1"]
    G --> H["预训练深度估计模型（DPT head）得 D_t+1，用于自回归"]
    H -.->|"下一步输入"| A
```

图依据：论文 §3 / Fig.2

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 297/571 |
| 分组 | 812 Manipulation |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2505.10075> |
| 代码/项目 | <https://github.com/sharinka0715/FlowDreamer/> |

## 核心机制（归纳）

### 策展导读要点

RGB-D world model with flow-based motion representations for robot manipulation.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2505.10075) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **812 Manipulation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「FlowDreamer」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **812 Manipulation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`sharinka0715/FlowDreamer@c7f2476`）：** 仓内含 21 个源码/配置条目，关键入口为 `main.py`。

### 源码运行时序图

已浅克隆并核查官方仓库 `sharinka0715/FlowDreamer@c7f2476`（21 个源码/配置条目；入口文件：`main.py`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "main.py (Args)"
    participant Runner as "Model & Rollout Runtime"
    participant Repo as "sharinka0715/FlowDreamer Core"
    User->>Entry: 启动执行（python main.py）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Entry->>Repo: 执行核心循环（模型前向 / 状态预测 / 优化）
    Repo-->>User: 输出运行日志、权重检查点或评测结果
```

图依据：仓库 `sharinka0715/FlowDreamer`（commit `c7f2476`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2505_10075_flowdreamer-a-rgb-d-world-model-with-flo.md`](../../sources/papers/sun_awesome_wm_2505_10075_flowdreamer-a-rgb-d-world-model-with-flo.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2505.10075>
- [arXiv PDF](https://arxiv.org/pdf/2505.10075)：已通读方法部分（实验与附录以略读为准）：§3 总览、3.1 背景、3.2 动力学预测、3.3 未来生成（含 Fig.2）；§4 实验起始与结果表（略读）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2505.10075)
