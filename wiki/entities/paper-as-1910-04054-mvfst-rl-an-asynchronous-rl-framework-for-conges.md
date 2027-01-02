---
type: entity
tags: [paper, curated-index, awesome-sim2real, longchao-sim2real]
status: complete
updated: 2027-01-02
arxiv: "1910.04054"
summary: "LongchaoDa AwesomeSim2Real 收录；分组 Action / Action Delay。 本页是清单索引，细节以原文为准。"
related:
  - ../entities/awesome-sim2real.md
  - ../overview/lc-awesome-sim2real-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/lc_awesome_sim2real_1910_04054_mvfst-rl-an-asynchronous-rl-framework-fo.md
  - ../../sources/papers/lc_awesome_sim2real_catalog.md
  - ../../sources/repos/awesome-sim2real.md
original: ../../sources/papers/lc_awesome_sim2real_1910_04054_mvfst-rl-an-asynchronous-rl-framework-fo.md
authors:
  - "Viswanath Sivakumar"
  - "Olivier Delalleau"
  - "Tim Rocktäschel"
  - "Alexander H. Miller"
  - "Heinrich Küttler"
  - "Nantas Nardelli"
  - "Mike Rabbat"
  - "Joelle Pineau"
  - "Sebastian Riedel"
---

# Mvfst-rl

**Mvfst-rl: An asynchronous rl framework for congestion control with delayed actions** 收录于 [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real) **第 010/139** 篇，分组 **Action / Action Delay**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:1910.04054v4 作者元数据](https://arxiv.org/abs/1910.04054v4)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

LongchaoDa AwesomeSim2Real 收录；分组 Action / Action Delay。 本页是清单索引，细节以原文为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| MDP | Markov Decision Process | 状态–动作–转移–奖励形式化 |
| DR | Domain Randomization | 域随机化 |
| FM | Foundation Model | 大模型/基础模型增强迁移 |

## 为什么重要

- LongchaoDa AwesomeSim2Real 收录；分组 Action / Action Delay。 本页是清单索引，细节以原文为准。
- 想横向对照同一分组的其他工作，可以从 [AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md) 逐条展开。
- 顺着列表实体 [AwesomeSim2Real](../entities/awesome-sim2real.md) 与站内 Sim2Real 方法/任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart LR
  subgraph env["环境：Pantheon 仿真器（每个 actor 一个，随机网络场景）"]
    SENDER["MVFST 发送端\nQUIC + RL 拥塞控制器"]
    RECV["接收端"]
    SENDER -->|"数据包"| RECV
    RECV -->|"ACK"| SENDER
  end
  SENDER -->|"100ms 窗口网络统计 + 历史动作\n异步 RPC 状态更新"| ACTOR["TorchBeast actor\n执行模型"]
  ACTOR -->|"cwnd 更新动作\n异步下发，不阻塞发送端"| SENDER
  ACTOR -->|"完整轨迹\n30s 一个 episode"| LEARNER["IMPALA learner\nV-trace 离策略修正"]
  LEARNER -->|"更新策略参数"| ACTOR
  LEARNER --> EXPORT["训练后导出 TorchScript\n在 C++ 主机内直接运行，无需 RPC"]
```

图依据：论文 §3（状态/动作/奖励）、§4 / Fig.2b（训练架构）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 010/139 |
| 分组 | Action / Action Delay |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/1910.04054> |

## 核心机制（归纳）

### 策展导读要点

LongchaoDa AwesomeSim2Real 收录；分组 Action / Action Delay。 本页是清单索引，细节以原文为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/1910.04054) 为准。
- 横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 的 **Action / Action Delay** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome 列表可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Mvfst-rl」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Action / Action Delay**；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **官方源码与复现检查：** 官方仓库 <https://github.com/facebookresearch/mvfst-rl> 已克隆核查，并对照 已核对论文全文文本（`/tmp/b9_pdfs/1910.04054.txt`） 校验了入口脚本与环境配置；实际运行须按上游年代匹配对应的 Python/PyTorch/Gym/CARLA 历史依赖。

### 源码运行时序图

依据 `facebookresearch/mvfst-rl` `train/learner.py`、`train/pantheon_env.py` 与 `traffic_gen/main.cpp`，展示 mvfst QUIC 流量生成、Pantheon 网络仿真与 TorchBeast 异步 IMPALA 学习架构。

```mermaid
sequenceDiagram
  autonumber
  participant Gen as "traffic_gen/main.cpp (mvfst QUIC)"
  participant Pan as "train/pantheon_env.py"
  participant Learn as "train/learner.py (IMPALA + V-trace)"
  Gen->>Pan: 在真实/校准网络仿真信道下发送 QUIC 流并记录延迟/吞吐
  Pan-->>Learn: 发送状态观测与奖励到异步分布式学习器队列
  Learn->>Learn: 使用 V-trace 离策略修正更新拥塞控制策略权重并同步给 Actor
```

## 局限与风险：常见误区

1. 不要把 Awesome 条目的分组标签当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[AwesomeSim2Real](../entities/awesome-sim2real.md)
- 技术地图：[AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md)
- 方法/任务：[sim2real.md](../concepts/sim2real.md)

- [强化学习](../methods/reinforcement-learning.md)：了解基于奖励的策略学习。
- [策略优化](../methods/policy-optimization.md)：了解策略训练与优化。

## 参考来源

- [`sources/papers/lc_awesome_sim2real_1910_04054_mvfst-rl-an-asynchronous-rl-framework-fo.md`](../../sources/papers/lc_awesome_sim2real_1910_04054_mvfst-rl-an-asynchronous-rl-framework-fo.md) — 本条目策展摘录
- [`sources/papers/lc_awesome_sim2real_catalog.md`](../../sources/papers/lc_awesome_sim2real_catalog.md) — 列表总表
- [`sources/repos/awesome-sim2real.md`](../../sources/repos/awesome-sim2real.md)
- 论文：<https://arxiv.org/abs/1910.04054>
- [arXiv PDF](https://arxiv.org/pdf/1910.04054)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3 带延迟动作的 MDP、§4 MVFST-RL 框架、§5 实验设置

## 推荐继续阅读

- [AwesomeSim2Real 仓库](https://github.com/LongchaoDa/AwesomeSim2Real)
- [原文](https://arxiv.org/abs/1910.04054)
