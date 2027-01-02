---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2504.19322"
venue: "Robotics: Science and Systems (RSS) 2025"
code: "https://github.com/leggedrobotics/fdm"
summary: "RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。"
original: ../../sources/papers/rcl_awesome_wam_2504_19322_learned-perceptive-forward-dynamics-mode.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2504_19322_learned-perceptive-forward-dynamics-mode.md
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
  - "Pascal Roth"
  - "Jonas Frey"
  - "Cesar Cadena"
  - "Marco Hutter"
institutions: [eth, max-planck, nvidia]
---

# Learned Perceptive Forward Dynamics Model for Safe and Platform-aware Robotic...

**Learned Perceptive Forward Dynamics Model for Safe and Platform-aware Robotic Navigation** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 406/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2504.19322v2 作者元数据](https://arxiv.org/abs/2504.19322v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2504.19322v2 同版本原文署名区](https://arxiv.org/html/2504.19322v2)，核对论文标题；明确匹配的已注册机构：ETH Zurich、Max Planck、NVIDIA。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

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
    A["数据采集<br/>并行仿真 + ANYmal 真机"] --> B["回放缓冲区<br/>本体感知 · 高度图 · 速度指令 · 位姿"]
    A -.->|早期| C["随机时间相关指令采样"]
    A -.->|后期| D["MPPI 规划器指令采样"]
    B --> E["子轨迹采样<br/>历史 10 状态 · 预测 10 状态"]
    E --> F["历史 GRU + 高度图卷积编码"]
    F --> G["前向预测 GRU<br/>以动作编码序列为输入"]
    G --> H["预测头 1：速度修正量 Δa → 积分得 SE2 位姿"]
    G --> I["预测头 2：失败风险 r"]
    H --> J["损失 L = L_pose + L_risk + L_stop"]
    I --> J
    H --> K["MPPI 规划<br/>扰动初始解得动作轨迹群"]
    I --> K
    K --> L["奖励 R = λ_pose·R_pose + λ_risk·R_risk<br/>FDM 预测位姿与风险"]
    L -->|k 次迭代取最大奖励序列| M["执行速度指令"]
```

图依据：论文 §V-A 数据采集、§V-B 模型结构、§V-C 损失、§V-D 路径规划 / Fig. 2、Fig. 3。

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `leggedrobotics/fdm` 提供仿真训练与策略运行入口 `exts/fdm/fdm/runner/trainer/utils.py`、`exts/fdm/fdm/runner/trainer/trainer.py` 与模块 `exts/fdm/fdm/runner/trainer/trainer_cfg.py`（检出类/函数 `Trainer, TrainerBaseCfg, EarlyStopping`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as exts/fdm/fdm/runner/trainer/utils.py
    participant ENV as exts/fdm/fdm/runner/trainer/trainer.py
    participant POL as exts/fdm/fdm/runner/trainer/trainer_cfg.py
    participant SIM as torch
    CLI->>ENV: Parse args & initialize environment via combined_dataloader
    ENV->>SIM: Step physics & sample observations/rewards
    SIM-->>POL: Feed proprioception / visual observation tensor
    POL->>ENV: Compute action via Trainer and log rollout/checkpoint
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 406/564 |
| 分组 | WAMs |
| 出处 | Robotics: Science and Systems (RSS) 2025 |
| 论文 | <https://www.roboticsproceedings.org/rss21/p001.html> |
| 代码/项目 | <https://github.com/leggedrobotics/fdm> |
| 子类 / 象限 | 导航 · 三维多视角建模 · 四象限外 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://www.roboticsproceedings.org/rss21/p001.html) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Learned Perceptive Forward Dynamics Model for Safe and Platform-aware Robotic...」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2504_19322_learned-perceptive-forward-dynamics-mode.md`](../../sources/papers/rcl_awesome_wam_2504_19322_learned-perceptive-forward-dynamics-mode.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://www.roboticsproceedings.org/rss21/p001.html>
- [arXiv PDF](https://arxiv.org/pdf/2504.19322)：已通读方法部分（实验与附录以略读为准）：§IV 问题陈述、§V 方法（A–D，含 Fig. 2、Fig. 3）、§VI 实验设定与训练细节；其余实验与附录略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://www.roboticsproceedings.org/rss21/p001.html)
