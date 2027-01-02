---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2508.15874"
venue: "2025"
code: "https://github.com/PlantPotatoOnMoon/SpatialPolicy"
summary: "RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。"
original: ../../sources/papers/rcl_awesome_wam_2508_15874_spatial-policy-guiding-visuomotor-roboti.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2508_15874_spatial-policy-guiding-visuomotor-roboti.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
authors:
  - "Yijun Liu"
  - "Yuwei Liu"
  - "Yuan Meng"
  - "Jieheng Zhang"
  - "Yuwei Zhou"
  - "Ye Li"
  - "Jiacheng Jiang"
  - "Kangye Ji"
  - "Shijia Ge"
  - "Zhi Wang"
  - "Wenwu Zhu"
institutions: [tsinghua, bjut]
---

# Spatial Policy

**Spatial Policy: Guiding Visuomotor Robotic Manipulation with Spatial-Aware Modeling and Reasoning** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 482/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2508.15874v2 作者元数据](https://arxiv.org/abs/2508.15874v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2508.15874v2 同版本原文署名区](https://arxiv.org/html/2508.15874v2)，核对论文标题；明确匹配的已注册机构：Tsinghua University、Beijing University of Technology。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["初始观测帧 I0 + 任务文本 (CLIP 编码 z_task)"] --> B["VLM (GPT-4o)<br/>由末端-目标相对偏移 Δp 生成<br/>Spatial Plan Table (动作类型/方向/距离)"]
    B --> C["子目标嵌入 e_subplan<br/>(动作嵌入+方向嵌入+距离 MLP)"]
    C --> D["全局条件 T = [z_task; e_1..e_n]"]
    A --> D
    D --> E["条件扩散 U-Net 视频生成<br/>预测未来 7 帧"]
    E --> F{"GPT-4o 视频一致性检查"}
    F -->|"未通过"| E
    F -->|"通过"| G["取生成视频中的目标图 I_goal"]
    G --> H["Flow-Based 动作预测<br/>输入: I_cur, I_goal, 机械臂坐标 p_cur, Farnebäck 光流 F_t"]
    H --> I["U-Net Diffusion Policy<br/>输出动作序列 a_0:H-1"]
    I --> J["环境逐步执行"]
    J --> K{"规则式策略诊断<br/>位置漂移/行为停滞?"}
    K -->|"触发"| L["重算末端-目标偏移<br/>GPT-4o 更新 Spatial Plan Table"]
    L --> D
    K -->|"正常"| J
```

图依据：论文 §3 Spatial Policy（§3.1–3.3）/ Fig.1

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `PlantPotatoOnMoon/SpatialPolicy` 提供模型推理/评测/部署入口 `flowdiffusion/train_mw.py`、`flowdiffusion/train_real.py` 与 `flowdiffusion/train_thor.py`（代码检出 `TrainLoop, main`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as flowdiffusion/train_mw.py
    participant SRV as flowdiffusion/train_real.py
    participant MOD as flowdiffusion/train_thor.py
    participant ROB as goal_diffusion
    CLI->>SRV: Start policy runner via main
    ROB->>SRV: Send multi-view image, state, and task instruction
    SRV->>MOD: Forward world/action model TrainLoop
    MOD-->>ROB: Return denoised / decoded action chunk for closed-loop step
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 482/564 |
| 分组 | WAMs |
| 出处 | 2025 |
| 论文 | <https://arxiv.org/abs/2508.15874> |
| 代码/项目 | <https://github.com/PlantPotatoOnMoon/SpatialPolicy> |
| 子类 / 象限 | 视觉规划与IDM · 三维多视角建模 · Q4 · Dual-system × IDM |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2508.15874) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Spatial Policy」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 常见误区与局限

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2508_15874_spatial-policy-guiding-visuomotor-roboti.md`](../../sources/papers/rcl_awesome_wam_2508_15874_spatial-policy-guiding-visuomotor-roboti.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2508.15874>
- [arXiv PDF](https://arxiv.org/pdf/2508.15874)：已通读方法部分（实验与附录以略读为准）：§3 Spatial Policy（3.1–3.3）、§4 实验设定

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2508.15874)
