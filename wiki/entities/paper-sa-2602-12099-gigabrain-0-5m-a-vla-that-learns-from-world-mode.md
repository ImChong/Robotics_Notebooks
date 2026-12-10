---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2602.12099"
venue: "arXiv 2026"
code: https://github.com/open-gigaai/giga-brain-0
summary: "VLA that learns from world model-based RL."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2602_12099_gigabrain-0-5m-a-vla-that-learns-from-wo.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2602_12099_gigabrain-0-5m-a-vla-that-learns-from-wo.md
---

# GigaBrain-0.5M\*

**GigaBrain-0.5M\*: a VLA That Learns From World Model-Based Reinforcement Learning** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 220/571** 篇，分组 **63 World Models for VLA Training & Evaluation Combining Paradigms**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

VLA that learns from world model-based RL.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- VLA that learns from world model-based RL.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    S1["阶段 1：世界模型预训练<br/>Wan2.2 DiT，flow matching<br/>联合预测未来视觉潜变量与价值"] --> S2
    P0["GigaBrain-0.5 预训练检查点<br/>PaliGemma-2 VLM + 动作 DiT"] --> S2
    S2["阶段 2：世界模型条件策略训练<br/>输入未来状态 token z + 优势指示 I"] --> S3
    S2 -.-> ADV["价值 → n 步 TD 优势 A → 二值指示 I"]
    S3["阶段 3：人在回路 rollout 数据采集<br/>自主执行 + 专家干预，去除干预边界伪影"] --> S4
    S4["阶段 4：用 rollout 数据持续训练策略<br/>世界模型同步用 HILR 数据 + 基础数据训练"]
    S4 -->|"迭代闭环"| S3
    S4 --> INF{"推理：固定 I = 1"}
    INF --> E1["高效模式：绕过世界模型，z 不可见"]
    INF --> E2["标准模式：世界模型生成 z 提供前瞻"]
```

图依据：论文 §3.1–3.2（RAMP 四阶段与推理）/ Fig.2

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 220/571 |
| 分组 | 63 World Models for VLA Training & Evaluation Combining Paradigms |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2602.12099> |
| 代码/项目 | <https://github.com/open-gigaai/giga-brain-0> |

## 核心机制（归纳）

### 策展导读要点

VLA that learns from world model-based RL.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2602.12099) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **63 World Models for VLA Training & Evaluation Combining Paradigms** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「GigaBrain-0.5M\*」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **63 World Models for VLA Training & Evaluation Combining Paradigms**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 工程实践

- 源码提供 `configs/` 下各微调/后训练配置与 `scripts/compute_norm_stats_fast.py`（LeRobot Parquet 统计），可通过 `configs/robocoliseum_posttrain_release/train_manip.sh` 启动训练及 `configs/ebench_posttrain_release/eval_ebench/scripts/ebench_eval_client.py` 连线 EBench 评测。

## 源码运行时序图

以下时序基于 `open-gigaai/giga-brain-0 @ 5f450a9` 中的 `configs/robocoliseum_posttrain_release/train_manip.sh` 与 `configs/ebench_posttrain_release/eval_ebench/scripts/ebench_eval_client.py` 核对整理：

```mermaid
sequenceDiagram
    autonumber
    actor Dev as 开发者 / 评测调度
    participant Train as train_manip.sh / giga_brain_0
    participant Norm as scripts/compute_norm_stats_fast.py
    participant Client as ebench_eval_client.py
    participant Server as GigaBrain VLA Inference Server

    Dev->>Norm: 读取 LeRobot Parquet 数据并计算归一化统计
    Dev->>Train: 启动后训练/微调配置 (需 GIGABRAIN_PROJECT_ROOT 与 GIGA_TRAIN_ROOT)
    Dev->>Client: 启动 EBench 评测客户端 (STATE_DIM=14, ACTION_DIM=17)
    Client->>Server: Ping 并执行 WARMUP_STEPS=3 次预热
    loop 回合评测循环
        Client->>Server: 发送多视角图像与本体状态
        Server-->>Client: 返回动作块 (含双臂与底盘 step delta)
        Client->>Client: 提交至 GenManip step 环境并记录成功率
    end
```

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2602_12099_gigabrain-0-5m-a-vla-that-learns-from-wo.md`](../../sources/papers/sun_awesome_wm_2602_12099_gigabrain-0-5m-a-vla-that-learns-from-wo.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2602.12099>
- [arXiv PDF](https://arxiv.org/pdf/2602.12099)：已通读方法部分（实验与附录以略读为准）：Abstract、§1–2、§3.1 GigaBrain-0.5、§3.2 RAMP（四阶段与推理）、§4 实验概述

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2602.12099)
