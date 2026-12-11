---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-12-10
arxiv: "2402.11502"
venue: "arXiv 2024"
code: "https://github.com/wzzheng/GenAD"
summary: "Generative end-to-end autonomous driving."
original: ../../sources/papers/sun_awesome_wm_2402_11502_genad-generative-end-to-end-autonomous-d.md
sources:
  - ../../sources/papers/sun_awesome_wm_2402_11502_genad-generative-end-to-end-autonomous-d.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
---

# GenAD: Generative End-to-End Autonomous Driving（arXiv:2402.11502）

**GenAD: Generative End-to-End Autonomous Driving** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 438/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Generative end-to-end autonomous driving.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Generative end-to-end autonomous driving.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  IMG["环视相机图像"] --> BEV["图像骨干 + 可变形注意力\n得到 BEV 特征 (对齐过去 p 帧)"]
  BEV --> MAP["地图 token M\n全局交叉注意力 (车道线 / 道路边界 / 人行横道)"]
  BEV --> AGT["agent token A\n可变形交叉注意力 (3D 检测头)"]
  AGT --> INS["加入 ego token\n自注意力得到实例 token I"]
  MAP -->|"交叉注意力注入地图信息"| INS
  subgraph PRIOR["轨迹先验建模 (训练)"]
    GT["真值未来轨迹"] --> EF["未来轨迹编码器 e_f\n输出高斯分布 N(μ_f, σ_f)"]
  end
  INS --> EI["实例编码器 e_i\n输出高斯分布 N(μ_i, σ_i)"]
  EI --> Z["采样隐变量 z"]
  Z --> GRU["GRU 未来轨迹生成器 g\n在隐空间逐步推演 z_t+1"]
  GRU --> DEC["路点解码器 d_w\n逐步解码路点"]
  DEC --> OUT["agent 运动预测 + 自车规划轨迹"]
  EF -.->|"KL 散度匹配"| EI
```

图依据：论文 §3.1 实例中心场景表示、§3.2 轨迹先验建模、§3.3 隐空间未来轨迹生成、§3.4 训练目标（KL 分布匹配）与 Fig. 2 / Fig. 3。

## 核心机制（归纳）

### 策展导读要点

Generative end-to-end autonomous driving.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 工程实践

### 源码运行时序图

官方仓库 `wzzheng/GenAD` 提供基准运行与评测脚本 `tools/dist_train_multi_nodes.sh`、`closed-loop/mmcv/runner/hooks/evaluation.py` 与 `closed-loop/adzoo/vad/multi_node_train.sh`（检出入口符号 `EvalHook`）。

```mermaid
sequenceDiagram
    autonumber
    participant RUN as tools/dist_train_multi_nodes.sh
    participant HARN as closed-loop/mmcv/runner/hooks/evaluation.py
    participant AGT as closed-loop/adzoo/vad/multi_node_train.sh
    participant MET as torch
    RUN->>HARN: Load benchmark manifest and task suite via run
    HARN->>AGT: Dispatch task observation and query EvalHook
    AGT-->>HARN: Output predicted action / trajectory trace
    HARN->>MET: Compute task metrics and export evaluation report
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 438/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2402.11502> |
| 代码/项目 | <https://github.com/wzzheng/GenAD> |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2402.11502) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「GenAD」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 常见误区与局限

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2402_11502_genad-generative-end-to-end-autonomous-d.md`](../../sources/papers/sun_awesome_wm_2402_11502_genad-generative-end-to-end-autonomous-d.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2402.11502>
- [arXiv PDF](https://arxiv.org/pdf/2402.11502)：已通读方法部分（实验与附录以略读为准）：§3 Proposed Approach（3.1–3.4）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2402.11502)
