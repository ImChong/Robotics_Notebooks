---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2603.22078"
venue: "2026"
code: "https://github.com/Robot-Robustness/RoboTwin2.0-Plus"
summary: "RCL Awesome WAM 清单收录（Benchmarks & simulators）；细节以原文 PDF / 项目页为准。"
original: ../../sources/papers/rcl_awesome_wam_2603_22078_do-world-action-models-generalize-better.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2603_22078_do-world-action-models-generalize-better.md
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
  - "Zhanguang Zhang"
  - "Zhiyuan Li"
  - "Behnam Rahmati"
  - "Rui Heng Yang"
  - "Yintao Ma"
  - "Amir Rasouli"
  - "Sajjad Pakdamansavoji"
  - "Yangzheng Wu"
  - "Lingfeng Zhang"
  - "Tongtong Cao"
  - "Feng Wen"
  - "Xinyu Wang"
  - "Xingyue Quan"
  - "Yingxue Zhang"
institutions: [utoronto]
---

# Do World Action Models Generalize Better than VLAs? A Robustness Study

**Do World Action Models Generalize Better than VLAs? A Robustness Study** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 012/564** 篇，分组 **Benchmarks & simulators**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2603.22078v5 作者元数据](https://arxiv.org/abs/2603.22078v5)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2603.22078v5 同版本原文署名区](https://arxiv.org/html/2603.22078v5)，核对论文标题；明确匹配的已注册机构：University of Toronto。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

RCL Awesome WAM 清单收录（Benchmarks & simulators）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（Benchmarks & simulators）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  Q["研究问题：WAM 是否比 VLA 更鲁棒？<br/>（同类 WAM 来自视频世界模型预训练）"]
  Q --> B["评测基准（§3.1）"]
  B --> B1["LIBERO-Plus：单臂 Franka，7 类扰动"]
  B --> B2["RoboTwin 2.0-Plus：双臂 Aloha-Agilex<br/>沿用 LIBERO-Plus 扰动协议"]
  B2 --> P["扰动轴：Camera · Robot · Language · Light<br/>Background · Noise · Layout"]
  Q --> M["被评模型（§3.2，使用公开 checkpoint）"]
  M --> M1["VLA：π0.5、X-VLA 等"]
  M --> M2["VLA + WM（含辅助世界建模目标）：MOTUS、VLA-JEPA"]
  M --> M3["WAM：LingBot-VA、Fast-WAM、GE-Act、Cosmos-Policy"]
  B1 --> R["各扰动类别下的成功率"]
  P --> R
  M1 --> R
  M2 --> R
  M3 --> R
  R --> RQ1["RQ1 WAM 对扰动是否鲁棒"]
  R --> RQ2["RQ2 优势是否在各扰动类型上一致"]
  R --> RQ3["RQ3 如何解释 VLA 与 WAM 的差异"]
  R --> RQ4["RQ4 WAM 的运行时特性（推理开销）"]
```

图依据：评测协议与研究设计图，依据论文 §3.1（Datasets）、§3.2（Evaluation Methods）、§3.3 开头的 RQ1–RQ4；图中不含结论数字。

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（Benchmarks & simulators）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `Robot-Robustness/RoboTwin2.0-Plus` 提供模型推理/评测/部署入口 `policy/pi0/packages/openpi-client/src/openpi_client/runtime/agent.py`、`policy/pi05/packages/openpi-client/src/openpi_client/runtime/agent.py` 与 `policy/pi0/packages/openpi-client/src/openpi_client/runtime/agents/policy_agent.py`（代码检出 `Agent, PolicyAgent`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as policy/pi0/packages/openpi-client/src/openpi_cli
    participant SRV as policy/pi05/packages/openpi-client/src/openpi_cl
    participant MOD as policy/pi0/packages/openpi-client/src/openpi_cli
    participant ROB as typing_extensions
    CLI->>SRV: Start policy runner via main
    ROB->>SRV: Send multi-view image, state, and task instruction
    SRV->>MOD: Forward world/action model Agent
    MOD-->>ROB: Return denoised / decoded action chunk for closed-loop step
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 012/564 |
| 分组 | Benchmarks & simulators |
| 出处 | 2026 |
| 论文 | <https://arxiv.org/abs/2603.22078> |
| 代码/项目 | <https://github.com/Robot-Robustness/RoboTwin2.0-Plus> |
| 子类 / 象限 | 机器人操作基准 · 鲁棒性与泛化评测 · 评测协议与诊断 · 不适用 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2603.22078) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Benchmarks & simulators** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Do World Action Models Generalize Better than VLAs? A Robustness Study」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Benchmarks & simulators**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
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

- [`sources/papers/rcl_awesome_wam_2603_22078_do-world-action-models-generalize-better.md`](../../sources/papers/rcl_awesome_wam_2603_22078_do-world-action-models-generalize-better.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2603.22078>
- [arXiv PDF](https://arxiv.org/pdf/2603.22078)：已读与流程图相关的章节（其余部分以略读为准）：摘要、§1、§2（含 Tab. 1 的 WAM 对比与 §2.3）、§3.1–§3.2、§3.3 开头与 RQ 列表、§4 结论；§3.3 各 RQ 的具体结果与附录略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2603.22078)
