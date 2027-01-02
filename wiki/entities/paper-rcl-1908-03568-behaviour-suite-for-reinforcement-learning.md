---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "1908.03568"
venue: "ICLR 2020"
code: "https://github.com/deepmind/bsuite"
summary: "RCL Awesome WAM 清单收录（Benchmarks & simulators）；细节以原文 PDF / 项目页为准。"
original: ../../sources/papers/rcl_awesome_wam_1908_03568_behaviour-suite-for-reinforcement-learni.md
sources:
  - ../../sources/papers/rcl_awesome_wam_1908_03568_behaviour-suite-for-reinforcement-learni.md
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
  - "Ian Osband"
  - "Yotam Doron"
  - "Matteo Hessel"
  - "John Aslanides"
  - "Eren Sezener"
  - "Andre Saraiva"
  - "Katrina McKinney"
  - "Tor Lattimore"
  - "Csaba Szepesvari"
  - "Satinder Singh"
  - "Benjamin Van Roy"
  - "Richard Sutton"
  - "David Silver"
  - "Hado Van Hasselt"
institutions: [google-deepmind]
---

# Behaviour Suite for Reinforcement Learning

**Behaviour Suite for Reinforcement Learning** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 003/564** 篇，分组 **Benchmarks & simulators**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:1908.03568v3 作者元数据](https://arxiv.org/abs/1908.03568v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:1908.03568v3 同版本原文署名区](https://arxiv.org/html/1908.03568v3)，核对论文标题；明确匹配的已注册机构：DeepMind。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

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
flowchart LR
  AGENT["待评估 RL agent\n实现 policy 与 update 方法"] --> LOOP["bsuite run loop\n遍历 sweep.SWEEP 中的 bsuite id"]
  subgraph exp["一个 bsuite 实验"]
    ENV["环境\n一组固定参数的环境\nbsuite.load_and_record 自动记录日志"]
    INTER["交互\n固定的交互规程，如 100 个 episode"]
  end
  LOOP --> ENV
  ENV --> INTER
  INTER --> LOG["记录的行为数据"]
  LOG --> ANALYSIS["分析\nJupyter notebook：各实验得分映射到 [0,1]"]
  ANALYSIS --> RADAR["雷达图\n汇总 7 项核心能力"]
```

图依据：论文 §2（实验 = 环境 + 交互 + 分析）、§3（使用方式）、§4（代码结构）、Fig.5。

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（Benchmarks & simulators）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `deepmind/bsuite` 提供基准运行与评测脚本 `run_on_gcp.sh`、`bsuite/baselines/random/run.py` 与 `bsuite/baselines/tf/dqn/run.py`（检出入口符号 `run, main`）。

```mermaid
sequenceDiagram
    autonumber
    participant RUN as run_on_gcp.sh
    participant HARN as bsuite/baselines/random/run.py
    participant AGT as bsuite/baselines/tf/dqn/run.py
    participant MET as absl
    RUN->>HARN: Load benchmark manifest and task suite via run
    HARN->>AGT: Dispatch task observation and query main
    AGT-->>HARN: Output predicted action / trajectory trace
    HARN->>MET: Compute task metrics and export evaluation report
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 003/564 |
| 分组 | Benchmarks & simulators |
| 出处 | ICLR 2020 |
| 论文 | <https://iclr.cc/virtual/2020/poster/1492> |
| 代码/项目 | <https://github.com/deepmind/bsuite> |
| 子类 / 象限 | 强化学习基准 · 评测协议与诊断 · 不适用 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://iclr.cc/virtual/2020/poster/1492) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Benchmarks & simulators** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Behaviour Suite for Reinforcement Learning」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_1908_03568_behaviour-suite-for-reinforcement-learni.md`](../../sources/papers/rcl_awesome_wam_1908_03568_behaviour-suite-for-reinforcement-learni.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://iclr.cc/virtual/2020/poster/1492>
- [arXiv PDF](https://arxiv.org/pdf/1908.03568)：已通读方法部分（实验与附录以略读为准）：§2 实验定义、§3 使用方式、§4 代码结构

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://iclr.cc/virtual/2020/poster/1492)
