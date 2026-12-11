---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2506.13761"
venue: "arXiv 2025"
code: https://github.com/TritiumR/Prompting-with-the-Future
summary: "Open-world MPC with interactive digital twins."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2506_13761_prompting-with-the-future-open-world-mpc.md
sources:
  - ../../sources/papers/sun_awesome_wm_2506_13761_prompting-with-the-future-open-world-mpc.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# Prompting with the Future

**Prompting with the Future: Open-World MPC with Interactive Digital Twins** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 325/571** 篇，分组 **812 Manipulation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Open-world MPC with interactive digital twins.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Open-world MPC with interactive digital twins.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["输入：自然语言指令 l + 场景 RGB 视频扫描 v"] --> REC["2D Gaussian Splatting 得到 Gaussian 表示 G"]
    REC --> MESH["TSDF 融合：G → 网格 M"]
    MESH --> MOV["Molmo 按指令找关键可动物体 → SAM2 跨视角跟踪掩码<br/>→ 投回 3D 分割出可动物体网格"]
    MOV --> ANC["每个 Gaussian 绑定最近的可动网格，随其平移/旋转"]
    MOV --> SIM["物理模拟器 S + 机器人 URDF"]
    ANC --> DT["交互式数字孪生（网格管物理，Gaussian 管渲染）"]
    SIM --> DT
    subgraph MPC["模型预测控制：模拟信息提示（Simulation-Informed Prompting）"]
        SUB["VLM 子目标分解：由 I_0 与 l 生成子任务集 τ"]
        ACTV["VLM 依据当前观测选出当前子目标 τ_i"]
        CEM["CEM 从高斯分布采样候选动作 a_k"]
        FUT["数字孪生模拟 a_k 的后果，更新 G(T)<br/>渲染多视角未来观测（背景与机器人按深度合成）"]
        VIEW["VLM 自适应选择最有信息量的视角"]
        EVAL["VLM 分组评估预测结果，选出最能推进 τ_i 的结果"]
        ELITE["精英动作更新采样分布（共 3 轮）→ 取均值得到动作 a_t"]
        SUB --> ACTV --> CEM --> FUT
        ACTV --> VIEW --> FUT
        FUT --> EVAL --> ELITE
    end
    DT --> FUT
    IN --> SUB
    ELITE --> OUT["执行动作（6-DoF 夹爪位姿 + 开合），观测更新后重复规划"]
    OUT -.-> ACTV
```

图依据：论文 §III（问题设定）、§IV-A / Fig.2（交互式数字孪生构建）、§IV-B（模拟与渲染视觉提示）、§IV-C / Fig.3（子目标分解、自适应视角、CEM 采样规划）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 325/571 |
| 分组 | 812 Manipulation |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2506.13761> |
| 代码/项目 | <https://github.com/TritiumR/Prompting-with-the-Future> |

## 核心机制（归纳）

### 策展导读要点

Open-world MPC with interactive digital twins.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2506.13761) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **812 Manipulation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Prompting with the Future」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **812 Manipulation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`TritiumR/Prompting-with-the-Future@58aa591`）：** 仓内含 404 个源码/配置条目，关键入口为 `gaussians/submodules/diff-surfel-rasterization/setup.py`, `gaussians/submodules/simple-knn/setup.py`, `gaussians/train.py`。

### 源码运行时序图

已浅克隆并核查官方仓库 `TritiumR/Prompting-with-the-Future@58aa591`（404 个源码/配置条目；入口文件：`gaussians/submodules/diff-surfel-rasterization/setup.py`, `gaussians/submodules/simple-knn/setup.py`, `gaussians/train.py`, `main.py`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "gaussians/train.py (training, prepare_output_and_logger, trainin"
    participant Runner as "gaussians/submodules/simple-knn/setup.py"
    participant Repo as "TritiumR/Prompting-with-the-Future Core"
    User->>Entry: 启动执行（python main.py --scene_name basket_world --instruction 'put the ）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Repo-->>Entry: 输出训练权重 / 运行状态或配置环境
    User->>Runner: 调用下游脚本（gaussians/submodules/simple-knn/setup.py）
    Runner->>Repo: 执行前向预测 / 推理采样 / 评测指标计算
    Repo-->>User: 返回评估结果或生成序列输出
```

图依据：仓库 `TritiumR/Prompting-with-the-Future`（commit `58aa591`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2506_13761_prompting-with-the-future-open-world-mpc.md`](../../sources/papers/sun_awesome_wm_2506_13761_prompting-with-the-future-open-world-mpc.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2506.13761>
- [arXiv PDF](https://arxiv.org/pdf/2506.13761)：已通读方法部分（实验与附录以略读为准）：§III 问题设定、§IV-A/B/C 方法；§V 实验仅略读。

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2506.13761)
