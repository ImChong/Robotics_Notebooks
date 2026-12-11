---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2506.18903"
venue: "arXiv 2025"
code: https://github.com/runjiali-rl/vmem
summary: "Consistent interactive video scene generation with surfel-indexed view memory."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2506_18903_vmem-consistent-interactive-video-scene.md
sources:
  - ../../sources/papers/sun_awesome_wm_2506_18903_vmem-consistent-interactive-video-scene.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# VMem

**VMem: Consistent Interactive Video Scene Generation with Surfel-Indexed View Memory** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 008/571** 篇，分组 **101 Memory Mechanisms**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Consistent interactive video scene generation with surfel-indexed view memory.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Consistent interactive video scene generation with surfel-indexed view memory.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    CAM["目标相机位姿 c_T+1 … c_T+M"] --> AVG["计算平均位姿，并据此渲染 surfel 索引\n每个 surfel 记录观测过它的历史视图索引"]
    AVG --> VOTE["统计各历史视图索引在渲染像素中的出现频率\n取 top-K，并做非极大值抑制去冗余"]
    VOTE --> REF["检索到 K 张参考视图 (x_t, c_t)"]
    REF --> GEN["新视角生成器 ψ（基于 SEVA）\n输入参考图 + 参考/目标相机的 Plücker 嵌入"]
    CAM --> GEN
    GEN --> NEW["生成新视图 x_T+1 … x_T+M"]
    NEW --> PM["点图估计器（CUT3R）\n与检索到的参考视图联合估计点图，对齐到现有场景坐标"]
    PM --> SF["下采样点图 → 新建 surfel（中心/法线/半径）"]
    SF --> MG["与已有 surfel 匹配：距离与法线夹角满足阈值则追加帧索引，否则新增 surfel"]
    MG --> MEM["更新 Surfel 索引 S(s) → S(s+1) 与视图库 V(s) → V(s+1)"]
    MEM -->|"自回归，下一轮生成"| AVG
```

图依据：论文 §3.1–3.2 / Fig.2、Fig.4。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 008/571 |
| 分组 | 101 Memory Mechanisms |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2506.18903> |
| 代码/项目 | <https://github.com/runjiali-rl/vmem> |

## 核心机制（归纳）

### 策展导读要点

Consistent interactive video scene generation with surfel-indexed view memory.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2506.18903) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **101 Memory Mechanisms** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「VMem」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **101 Memory Mechanisms**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`runjiali-rl/vmem@39291e4`）：** 仓内含 185 个源码/配置条目，关键入口为 `app.py`, `extern/CUT3R/datasets_preprocess/generate_set_arkitscenes.py`, `extern/CUT3R/datasets_preprocess/generate_set_scannet.py`。

### 源码运行时序图

已浅克隆并核查官方仓库 `runjiali-rl/vmem@39291e4`（185 个源码/配置条目；入口文件：`app.py`, `extern/CUT3R/datasets_preprocess/generate_set_arkitscenes.py`, `extern/CUT3R/datasets_preprocess/generate_set_scannet.py`, `extern/CUT3R/datasets_preprocess/generate_set_scannetpp.py`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "extern/CUT3R/src/croco/stereoflow/train.py"
    participant Runner as "extern/CUT3R/datasets_preprocess/generate_set_arkitscenes.py (ge"
    participant Repo as "runjiali-rl/vmem Core"
    User->>Entry: 启动执行（bash conda create -n vmem python=3.10）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Repo-->>Entry: 输出训练权重 / 运行状态或配置环境
    User->>Runner: 调用下游脚本（extern/CUT3R/datasets_preprocess/generate_set_arkitscenes.py）
    Runner->>Repo: 执行前向预测 / 推理采样 / 评测指标计算
    Repo-->>User: 返回评估结果或生成序列输出
```

图依据：仓库 `runjiali-rl/vmem`（commit `39291e4`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2506_18903_vmem-consistent-interactive-video-scene.md`](../../sources/papers/sun_awesome_wm_2506_18903_vmem-consistent-interactive-video-scene.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2506.18903>
- [arXiv PDF](https://arxiv.org/pdf/2506.18903)：已通读方法部分（实验与附录以略读为准）：§3 方法（§3.1 Surfel-Indexed View Memory 读/写、§3.2 新视角生成器，含 Fig.2、Fig.4）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2506.18903)
