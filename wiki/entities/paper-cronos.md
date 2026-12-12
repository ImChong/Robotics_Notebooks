---
type: entity
project_id: cronos
tags:
  - paper
  - benchmark
  - evaluation
status: complete
updated: 2026-12-12
arxiv: "2611.05080"
project: https://embodiedai-ntu.github.io/cronos/
related:
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../overview/embodied-station-2026-11-05-43-papers-technology-map.md
  - ../overview/hub-embodied-eval-benchmark.md
original:
  - ../../sources/papers/last500-inbound-health-20261212-206.md
sources:
  - ../../sources/papers/last500-inbound-health-20261212-206.md
  - ../../sources/papers/cronos_arxiv_2611_05080.md
  - ../../sources/sites/cronos.md
  - ../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md
summary: "CRONOS（arXiv:2611.05080）：CRONOS 让下一项仿真任务从上一项留下的桌面开始。"
---

# CRONOS（arXiv:2611.05080）

**CRONOS**（*CRONOS: Benchmarking Non-Episodic Reinforcement Learning for Robotic Manipulation*，[arXiv:2611.05080](https://arxiv.org/abs/2611.05080)，[项目页](https://embodiedai-ntu.github.io/cronos/)）来自 [具身智能小站 2026-11-05 盘点](../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md)，属「策略泛化与评测」组。

## 一句话定义

**CRONOS 让下一项仿真任务从上一项留下的桌面开始。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CRONOS | CRONOS: Benchmarking Non-Episodic Reinforcement Learning for Robotic Manipulation | 本文方法 / 基准的简称 |

## 为什么重要

- 机械臂做完一项任务，谁来重摆桌面。作者比较了何时需要人工式复位，发现训练前期适当重置、后期重点处理无法恢复的场景，有助于策略学会连续操作。
- 开源结论：**项目页未列 GitHub**（步骤 2.5，2026-11-05）。项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
- 同期同组工作见 [接触丰富的手物重定向、分项泛化评测与手持夹爪示范：具身智能小站 11-05 期 43 篇阅读坐标](../overview/embodied-station-2026-11-05-43-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.05080](https://arxiv.org/abs/2611.05080) |
| **开源** | **项目页未列 GitHub** |
| **要点** | CRONOS 让下一项仿真任务从上一项留下的桌面开始。 |
| **文内指标** | 公众号转述：作者比较了何时需要人工式复位，发现训练前期适当重置、后期重点处理无法恢复的场景，有助于策略学会连续操作。 |

### 方法流程图

```mermaid
flowchart LR
    A["当前仿真桌面状态"] --> B["执行操作任务"]
    B --> C{"是否处于不可恢复状态"}
    C -->|"前期或不可恢复"| D["触发人工式复位"]
    C -->|"可继续"| E["保留当前桌面进入下一项任务"]
    D --> A
    E --> A
```

## 源码运行时序图

**不适用（项目页未列 GitHub）** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号转述：作者比较了何时需要人工式复位，发现训练前期适当重置、后期重点处理无法恢复的场景，有助于策略学会连续操作。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [接触丰富的手物重定向、分项泛化评测与手持夹爪示范：具身智能小站 11-05 期 43 篇阅读坐标](../overview/embodied-station-2026-11-05-43-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**机械臂做完一项任务，谁来重摆桌面：作者比较了何时需要人工式复位，发现训练前期适当重置、后期重点处理无法恢复的场景，有助于策略学会连续操作。**

1. 开源边界：**项目页未列 GitHub** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
2. 核心机制：CRONOS 让下一项仿真任务从上一项留下的桌面开始。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

对非回合训练分别记录场景、末端重置频率和交互预算，以解释效率变化。

## 局限与风险

依赖仿真特权的触发条件不能直接部署真机；免全场景重置不保证无人工干预。

### 原文核对：证据与适用边界

§4.1 说明末端重置影响初始分布漂移；限制指出启发式场景重置用特权仿真状态识别不可恢复情况。

依赖仿真特权的触发条件不能直接部署真机；免全场景重置不保证无人工干预。

## 关联页面

- [simulation-evaluation-infrastructure](../concepts/simulation-evaluation-infrastructure.md)
- [vla](../methods/vla.md)
- [imitation-learning](../methods/imitation-learning.md)
- [embodied-station-2026-11-05-43-papers-technology-map](../overview/embodied-station-2026-11-05-43-papers-technology-map.md)
- [具身评测基准选型闭环（知识链）](../overview/hub-embodied-eval-benchmark.md)

## 参考来源

- [固定版原文核对](../../sources/papers/last500-inbound-health-20261212-206.md)

- [cronos_arxiv_2611_05080.md](../../sources/papers/cronos_arxiv_2611_05080.md)
- [wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md](../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md)
- [arXiv:2611.05080](https://arxiv.org/abs/2611.05080)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.05080)
- [项目页](https://embodiedai-ntu.github.io/cronos/)
