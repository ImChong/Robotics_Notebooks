---
type: entity
project_id: frontier-llms-robocoliseum
tags:
  - paper
  - benchmark
  - evaluation
status: complete
updated: 2026-10-31
arxiv: "2610.27865"
project: https://robocoliseum.ai/leaderboard?metric=overall
related:
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-10-31-50-papers-technology-map.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
sources:
  - ../../sources/papers/frontier_llms_robocoliseum_arxiv_2610_27865.md
  - ../../sources/sites/frontier-llms-robocoliseum.md
  - ../../sources/blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md
summary: "Frontier LLMs RoboColiseum（arXiv:2610.27865）：Agent2Act在RoboColiseum统一观测、动作和反馈接口，对比指令、空间、操作与鲁棒性；结果显示模型各有长处，控制框架本身也影响表现。"
original:
  - ../../sources/papers/last500-20261212-rank-306.md
---

# Frontier LLMs RoboColiseum（arXiv:2610.27865）

**Frontier LLMs RoboColiseum**（*Frontier LLMs Enter the World of Robotics: A Cross-Model Evaluation on RoboColiseum*，[arXiv:2610.27865](https://arxiv.org/abs/2610.27865)，[项目页](https://robocoliseum.ai/leaderboard?metric=overall)）来自 [具身智能小站 2026-10-31 盘点](../../sources/blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md)，属「评测、基准与可靠性」组。

## 一句话定义

**Agent2Act在RoboColiseum统一观测、动作和反馈接口，对比指令、空间、操作与鲁棒性；结果显示模型各有长处，控制框架本身也影响表现。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Frontier LLMs RoboColiseum | Frontier LLMs Enter the World of Robotics: A Cross-Model Evaluation on RoboColiseum | 本文方法 / 基准的简称 |

## 工程实践

不将线上模型名次外推到其他具身评测；应锁定任务清单、模型版本和可用输入。

## 局限与风险

不将线上模型名次外推到其他具身评测；应锁定任务清单、模型版本和可用输入。

## 为什么重要

- 统一接口后，再比较模型控机器人。
- 开源结论：**项目页未列 GitHub**（步骤 2.5，2026-10-31）。项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
- 同期同组工作见 [单图重建仿真、VLA 适配评测与跨形态世界模型：具身智能小站 10-31 期 50 篇阅读坐标](../overview/embodied-station-2026-10-31-50-papers-technology-map.md)。

## 流程总览

```mermaid
flowchart TD
  TASK["RoboColiseum 原始任务指令<br/>（评测中不加补充提示）"] --> LLM
  OBS["观测：头部/左右腕相机图像 + 机器人状态 + 简要决策历史"] --> LLM["多模态 LLM 决策<br/>选择下一个操作目标、运动目标位姿与夹爪动作<br/>并给出预期可观察结果"]
  LLM <-->|"按需只读深度查询"| DEP["深度工具（仿真中带噪声）"]
  LLM --> VAL["Agent2Act 校验候选：运动学可行性 + 动作接口合规"]
  VAL -->|"全部不通过：返回拒绝原因，模型修订"| LLM
  VAL --> EXE["执行排名最高的可行候选<br/>转为机器人命令，在有限时域内执行"]
  EXE --> FB["新观测 + 实测机器人响应"]
  FB --> LLM
  EXE --> EVAL["RoboColiseum 原生评测判定任务结果<br/>独立于模型自身的完成判断"]
```

图依据：论文 §II-A / §II-C / §II-D 与 Fig. 1（Agent2Act 控制环；论文主体为跨模型评测，此图仅描述其评测用 harness）。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.27865](https://arxiv.org/abs/2610.27865) |
| **开源** | **项目页未列 GitHub** |
| **要点** | Agent2Act在RoboColiseum统一观测、动作和反馈接口，对比指令、空间、操作与鲁棒性；结果显示模型各有长处，控制框架本身也影响表现。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

## 源码运行时序图

**不适用（项目页未列 GitHub）** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [单图重建仿真、VLA 适配评测与跨形态世界模型：具身智能小站 10-31 期 50 篇阅读坐标](../overview/embodied-station-2026-10-31-50-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**统一接口后，再比较模型控机器人：Agent2Act在RoboColiseum统一观测、动作和反馈接口，对比指令、空间、操作与鲁棒性；结果显示模型各有长处，控制框架本身也影响表现。**

1. 开源边界：**项目页未列 GitHub** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
2. 核心机制：Agent2Act在RoboColiseum统一观测、动作和反馈接口，对比指令、空间、操作与鲁棒性；结果显示模型各有长处，控制框架本身也影响表现。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [simulation-evaluation-infrastructure](../concepts/simulation-evaluation-infrastructure.md)
- [vla](../methods/vla.md)
- [manipulation](../tasks/manipulation.md)
- [embodied-station-2026-10-31-50-papers-technology-map](../overview/embodied-station-2026-10-31-50-papers-technology-map.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 评测基准在选型闭环中的定位与取舍

## 参考来源

- [frontier_llms_robocoliseum_arxiv_2610_27865.md](../../sources/papers/frontier_llms_robocoliseum_arxiv_2610_27865.md)
- [wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md](../../sources/blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md)
- [arXiv:2610.27865](https://arxiv.org/abs/2610.27865)
- [arXiv PDF](https://arxiv.org/pdf/2610.27865)：已通读方法部分（实验与附录以略读为准）：§II Agent2Act harness（工作流、输入模块、动作校验与反馈、基准集成）、§III 评测结果、§IV harness 组件比较、§V 案例

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.27865)
- [项目页](https://robocoliseum.ai/leaderboard?metric=overall)


## 一手证据核对：表 I–V 与任务级得分

四模型对比按总分及四个方向分别统计，同一报告还将任务级指令遵循和空间推理表使用不同分组。

不将线上模型名次外推到其他具身评测；应锁定任务清单、模型版本和可用输入。

- [原文核对归档](../../sources/papers/last500-20261212-rank-306.md)。
