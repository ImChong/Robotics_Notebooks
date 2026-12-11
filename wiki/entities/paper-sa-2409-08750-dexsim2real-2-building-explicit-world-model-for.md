---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2409.08750"
venue: "arXiv 2024"
code: https://github.com/jiangtaoran/DexSim2Real2?tab=readme-ov-file
summary: "Builds explicit world models for precise articulated object dexterous manipulation."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2409_08750_dexsim2real-2-building-explicit-world-mo.md
sources:
  - ../../sources/papers/sun_awesome_wm_2409_08750_dexsim2real-2-building-explicit-world-mo.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# DexSim2Real$^2$

**DexSim2Real$^2$: Building Explicit World Model for Precise Articulated Object Dexterous Manipulation** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 283/571** 篇，分组 **812 Manipulation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Builds explicit world models for precise articulated object dexterous manipulation.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Builds explicit world models for precise articulated object dexterous manipulation.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["初始单帧观测<br/>(RGBD + 分割 mask)"] --> B["交互感知 Interactive Perception<br/>预测 affordance"]
    B --> B1["仿真自监督交互：Where2Act<br/>actionability / 动作提案 / 动作打分"]
    B --> B2["真实人类第一视角视频：VRB<br/>接触热图 + 接触后 2D 轨迹，转 3D"]
    B1 --> C["运动规划执行一步交互<br/>推动可动部件（不可推时改为抓把手）"]
    B2 --> C
    C --> D["获得 K+1 帧不同关节状态的观测"]
    D --> E["显式世界模型构建<br/>① 3D AIGC 生成规范网格"]
    E --> F["② 位姿与尺度估计<br/>(改进 FoundationPose + 可微渲染)"]
    F --> G["③ 可动部件分割<br/>SAMPart3D 子部件 + 帧间 Chamfer 距离 + 连通图 BFS"]
    G --> H["④ 运动学结构估计<br/>部件树 / 关节类型 / 轴与原点"]
    H --> I["URDF 数字孪生 + VHACD 凸分解<br/>载入物理仿真器"]
    I --> J["基于采样的 MPC (iCEM)<br/>在仿真中搜索轨迹以达 s_target"]
    K["灵巧手：eigengrasp + PCA<br/>降低动作维度"] --> J
    J --> L["真实机器人执行轨迹"]
```

图依据：论文 §III（Fig.2 总体框架）、§III-A / Fig.3（交互感知）、§III-B / Fig.4 + Algorithm 1（世界模型构建）、§III-C（采样式 MPC）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 283/571 |
| 分组 | 812 Manipulation |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2409.08750> |
| 代码/项目 | <https://github.com/jiangtaoran/DexSim2Real2?tab=readme-ov-file> |

## 核心机制（归纳）

### 策展导读要点

Builds explicit world models for precise articulated object dexterous manipulation.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2409.08750) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **812 Manipulation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「DexSim2Real$^2$」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **812 Manipulation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`jiangtaoran/DexSim2Real2@dbcb81f`）：** 仓内含 396 个源码/配置条目，关键入口为 `CEM/ManiSkill2-Learn/maniskill2_learn/apis/eval_script.py`, `CEM/ManiSkill2-Learn/maniskill2_learn/apis/run_rl.py`, `CEM/ManiSkill2-Learn/maniskill2_learn/apis/test.py`。

### 源码运行时序图

已浅克隆并核查官方仓库 `jiangtaoran/DexSim2Real2@dbcb81f`（396 个源码/配置条目；入口文件：`CEM/ManiSkill2-Learn/maniskill2_learn/apis/eval_script.py`, `CEM/ManiSkill2-Learn/maniskill2_learn/apis/run_rl.py`, `CEM/ManiSkill2-Learn/maniskill2_learn/apis/test.py`, `CEM/ManiSkill2-Learn/maniskill2_learn/apis/test_traj.py`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "CEM/ManiSkill2-Learn/maniskill2_learn/apis/run_rl.py (parse_args"
    participant Runner as "CEM/ManiSkill2-Learn/maniskill2_learn/apis/eval_script.py (recov"
    participant Repo as "jiangtaoran/DexSim2Real2 Core"
    User->>Entry: 启动执行（python run.py experiment=all_stereo.yaml）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Repo-->>Entry: 输出训练权重 / 运行状态或配置环境
    User->>Runner: 调用下游脚本（CEM/ManiSkill2-Learn/maniskill2_learn/apis/eval_script.py）
    Runner->>Repo: 执行前向预测 / 推理采样 / 评测指标计算
    Repo-->>User: 返回评估结果或生成序列输出
```

图依据：仓库 `jiangtaoran/DexSim2Real2`（commit `dbcb81f`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2409_08750_dexsim2real-2-building-explicit-world-mo.md`](../../sources/papers/sun_awesome_wm_2409_08750_dexsim2real-2-building-explicit-world-mo.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2409.08750>
- [arXiv PDF](https://arxiv.org/pdf/2409.08750)：已通读方法部分（实验与附录以略读为准）：§III 方法（III-A 交互感知、III-B 显式世界模型构建、III-C 采样式 MPC）、§IV 实验设定略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2409.08750)
