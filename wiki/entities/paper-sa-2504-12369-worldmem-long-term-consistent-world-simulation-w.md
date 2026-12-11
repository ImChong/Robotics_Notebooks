---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2504.12369"
venue: "arXiv 2025"
code: https://github.com/xizaoqu/WorldMem
summary: "Long-term consistent world simulation with memory."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2504_12369_worldmem-long-term-consistent-world-simu.md
sources:
  - ../../sources/papers/sun_awesome_wm_2504_12369_worldmem-long-term-consistent-world-simu.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# WORLDMEM

**WORLDMEM: Long-term Consistent World Simulation with Memory** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 184/571** 篇，分组 **52 Game & Open-World Exploration Application**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Long-term consistent world simulation with memory.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Long-term consistent world simulation with memory.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    ACT["用户动作(Minecraft 25 维)"] --> AEMB["MLP 投影为动作嵌入<br/>叠加去噪时间步嵌入，经 AdaLN 注入时间模块"]
    CTXF["上下文窗口内的已生成帧"] --> DIT
    AEMB --> DIT
    subgraph MEM["记忆机制 (§3.3–3.4)"]
        BANK["记忆库：(记忆帧 x, 位姿 p∈R^5, 时间戳 t)"]
        BANK --> RET["记忆检索：FOV 重叠比 o 与时间差 d 算置信度 α<br/>贪心选取最高 α，并按相似度阈值剔除相近项"]
        RET --> LM["L_M 个记忆单元"]
        LM --> SEMB["状态嵌入：位姿 Plücker 嵌入 + 时间戳 MLP<br/>采用相对状态(query 取零参考)"]
        SEMB --> ATT["State-aware 记忆交叉注意力<br/>Q 来自输入帧，K/V 来自记忆帧"]
    end
    CTXF --> ATT
    DIT["条件 DiT + Diffusion Forcing 自回归去噪<br/>空间/时间模块，时间模块用因果注意力"] --> NEW["生成新帧"]
    ATT --> DIT
    NEW -->|"写入记忆库(帧、位姿、时间戳)"| BANK
    NEW -->|"滑入上下文窗口"| CTXF
```

图依据：论文 §3.2–3.4 / Fig.2 / Algorithm 1（“新帧写回记忆库”据 §3.3 记忆库定义推断，正文未逐字描述写入时机；记忆帧作为干净输入的噪声设置见 §3.4）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 184/571 |
| 分组 | 52 Game & Open-World Exploration Application |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2504.12369> |
| 代码/项目 | <https://github.com/xizaoqu/WorldMem> |

## 核心机制（归纳）

### 策展导读要点

Long-term consistent world simulation with memory.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2504.12369) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **52 Game & Open-World Exploration Application** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「WORLDMEM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **52 Game & Open-World Exploration Application**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`xizaoqu/WorldMem@c1cc91b`）：** 仓内含 46 个源码/配置条目，关键入口为 `app.py`, `evaluate.sh`, `infer.sh`。

### 源码运行时序图

已浅克隆并核查官方仓库 `xizaoqu/WorldMem@c1cc91b`（46 个源码/配置条目；入口文件：`app.py`, `evaluate.sh`, `infer.sh`, `main.py`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "train_stage_1.sh"
    participant Runner as "evaluate.sh"
    participant Repo as "xizaoqu/WorldMem Core"
    User->>Entry: 启动执行（python app.py）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Repo-->>Entry: 输出训练权重 / 运行状态或配置环境
    User->>Runner: 调用下游脚本（evaluate.sh）
    Runner->>Repo: 执行前向预测 / 推理采样 / 评测指标计算
    Repo-->>User: 返回评估结果或生成序列输出
```

图依据：仓库 `xizaoqu/WorldMem`（commit `c1cc91b`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2504_12369_worldmem-long-term-consistent-world-simu.md`](../../sources/papers/sun_awesome_wm_2504_12369_worldmem-long-term-consistent-world-simu.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2504.12369>
- [arXiv PDF](https://arxiv.org/pdf/2504.12369)：已通读方法部分（实验与附录以略读为准）：摘要、§1、§3 WorldMem（3.1–3.4，含 Algorithm 1、Eq.1–6）、§4 实验开头

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2504.12369)
