---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2501.16733"
venue: "arXiv 2025"
code: https://github.com/gaoyinfeng/PIWM
summary: "Predictive individual world model for driving."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2501_16733_dream-to-drive-with-predictive-individua.md
sources:
  - ../../sources/papers/sun_awesome_wm_2501_16733_dream-to-drive-with-predictive-individua.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# Dream to Drive with Predictive Individual World Model

**Dream to Drive with Predictive Individual World Model** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 410/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Predictive individual world model for driving.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Predictive individual world model for driving.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    OBS["观测 x_t：自车与周围车辆的历史位置与朝向"] --> SPLIT["按与自车距离分组<br/>直接影响车 VDI / 潜在影响车 VPI"]
    SPLIT --> ENC["分支编码<br/>共享轨迹编码器 Enc_φ<br/>再接 ego / VDI / VPI 三个分支编码器，得到嵌入 e_t"]
    ENC --> RSSM["交互增强的 RSSM 转移模型<br/>分支 GRU 得确定性状态 h_t<br/>自注意力得车辆交互关系<br/>后验 z_t 用嵌入 e_t，先验 z̄_t 不用"]
    PREV["上一时刻潜状态 + 自车上一动作 a_t-1"] --> RSSM
    RSSM --> ST["潜状态 s_t = h_t, z_t"]
    ST --> DEC["未来解码：仅 ego 与 VDI 两个分支<br/>预测未来轨迹，使潜状态含意图信息"]
    ST --> CA["ego 交叉注意力融合 ego 与 VDI 状态"]
    CA --> RC["预测奖励 r_t 与继续标志 c_t"]
    CA --> AC["行为模型 Actor-Critic<br/>Actor 输出离散速度动作，Critic 估计回报<br/>梯度不回传到潜状态"]
    AC -->|"在世界模型想象序列中训练，想象步长 H=15"| RSSM
    AC -->|"部署到环境采集新经验"| BUF["回放缓冲区"]
    BUF -->|"采样序列训练 PIWM"| RSSM
```

图依据：论文 §III-B（PIWM）、§III-C（Behavior Generation）、§III-D（Learning Process）与 Fig. 2、Alg. 1。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 410/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2501.16733> |
| 代码/项目 | <https://github.com/gaoyinfeng/PIWM> |

## 核心机制（归纳）

### 策展导读要点

Predictive individual world model for driving.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2501.16733) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Dream to Drive with Predictive Individual World Model」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`gaoyinfeng/PIWM@e7cca94`）：** 仓内含 74 个源码/配置条目，关键入口为 `client_interface.py`, `dreamerv3/embodied/run/eval_only.py`, `dreamerv3/embodied/run/train.py`。

### 源码运行时序图

已浅克隆并核查官方仓库 `gaoyinfeng/PIWM@e7cca94`（74 个源码/配置条目；入口文件：`client_interface.py`, `dreamerv3/embodied/run/eval_only.py`, `dreamerv3/embodied/run/train.py`, `dreamerv3/embodied/run/train_eval.py`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "dreamerv3/embodied/run/eval_only.py (eval_only)"
    participant Runner as "Model & Rollout Runtime"
    participant Repo as "gaoyinfeng/PIWM Core"
    User->>Entry: 启动执行（python train.py --logdir {logdir} --configs interaction_predicti）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Entry->>Repo: 执行核心循环（模型前向 / 状态预测 / 优化）
    Repo-->>User: 输出运行日志、权重检查点或评测结果
```

图依据：仓库 `gaoyinfeng/PIWM`（commit `e7cca94`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2501_16733_dream-to-drive-with-predictive-individua.md`](../../sources/papers/sun_awesome_wm_2501_16733_dream-to-drive-with-predictive-individua.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2501.16733>
- [arXiv PDF](https://arxiv.org/pdf/2501.16733)：已通读方法部分（实验与附录以略读为准）：§III 方法（A 问题建模、B Predictive Individual World Model、C Behavior Generation、D Learning Process）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2501.16733)
