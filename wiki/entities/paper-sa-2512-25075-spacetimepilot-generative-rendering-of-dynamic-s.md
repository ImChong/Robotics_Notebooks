---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2512.25075"
venue: "arXiv 2025"
code: https://github.com/ZheningHuang/spacetimepilot
summary: "Generative rendering of dynamic scenes across space and time."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2512_25075_spacetimepilot-generative-rendering-of-d.md
sources:
  - ../../sources/papers/sun_awesome_wm_2512_25075_spacetimepilot-generative-rendering-of-d.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# SpaceTimePilot

**SpaceTimePilot: Generative Rendering of Dynamic Scenes Across Space and Time** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 088/571** 篇，分组 **42 Visual / Video World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Generative rendering of dynamic scenes across space and time.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Generative rendering of dynamic scenes across space and time.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["源视频 V_src"] --> P["预训练位姿估计器<br/>估计源/目标相机位姿"]
    CT["目标相机轨迹 c_trg"] --> E1
    P --> E1["相机编码 E_cam<br/>c_src 与 c_trg"]
    TS["时间控制 t_src, t_trg<br/>可倒放/冻结/慢放"] --> E2["动画时间嵌入 E_ani<br/>SinPE + 两层 Conv1D"]
    A --> VAE["3D VAE 编码为视频 token"]
    VAE --> ADD["token + E_cam + E_ani<br/>目标与源沿帧维拼接"]
    E1 --> ADD
    E2 --> ADD
    ADD --> DiT["Wan-2.1 T2V-1.3B 视频扩散 DiT"]
    DiT --> OUT["目标视频 V_trg<br/>相机与时间解耦控制"]
    OUT -. "长视频：以 V_prv 与 V_src 为条件<br/>自回归生成下一段" .-> ADD
    DS["训练数据：多视角视频 + 时间扭曲增强<br/>+ 合成数据集 Cam×Time"] -. 监督 .-> DiT
```

图依据：论文 §3.2 时间表示与数据、§3.3 源感知相机条件、§3.4 长视频自回归、§4 实现细节。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 088/571 |
| 分组 | 42 Visual / Video World Models |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2512.25075> |
| 代码/项目 | <https://github.com/ZheningHuang/spacetimepilot> |

## 核心机制（归纳）

### 策展导读要点

Generative rendering of dynamic scenes across space and time.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2512.25075) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **42 Visual / Video World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「SpaceTimePilot」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **42 Visual / Video World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`ZheningHuang/spacetimepilot@e9cd3f5`）：** 仓内含 36 个源码/配置条目，关键入口为 `inference_batch.py`。

### 源码运行时序图

已浅克隆并核查官方仓库 `ZheningHuang/spacetimepilot@e9cd3f5`（36 个源码/配置条目；入口文件：`inference_batch.py`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "inference_batch.py (Camera, parse_args, InferenceLightningModule"
    participant Runner as "Model & Rollout Runtime"
    participant Repo as "ZheningHuang/spacetimepilot Core"
    User->>Entry: 启动执行（bash git clone https://github.com/ZheningHuang/SpaceTimePilot.gi）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Entry->>Repo: 执行核心循环（模型前向 / 状态预测 / 优化）
    Repo-->>User: 输出运行日志、权重检查点或评测结果
```

图依据：仓库 `ZheningHuang/spacetimepilot`（commit `e9cd3f5`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2512_25075_spacetimepilot-generative-rendering-of-d.md`](../../sources/papers/sun_awesome_wm_2512_25075_spacetimepilot-generative-rendering-of-d.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2512.25075>
- [arXiv PDF](https://arxiv.org/pdf/2512.25075)：已通读方法部分（实验与附录以略读为准）：摘要、§3 方法（§3.1–3.4）、§4 实现细节

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2512.25075)
