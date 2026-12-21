---
type: entity
project_id: paper-cook-e
arxiv: "2612.27404"
project: https://worv-ai.github.io/COOK-E/
code: https://github.com/worv-ai/COOK-E
status: complete
updated: 2026-12-21
tags: [robotics, embodied-agent-benchmarking, ai-benchmark-evaluation]
summary: "在厨房里同时检验机器人有没有完成任务，以及它有没有让人更忙、等得更久。"
original: ../../sources/papers/paper-cook-e.md
sources:
  - ../../sources/papers/paper-cook-e.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/ai-benchmark-evaluation.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
---

# COOK-E：长时程厨房中的人机协作评测 / COOK-E: Beyond Solo Tasks, Towards Human-Robot Collaboration in Long-Horizon Kitchen Tasks

## 一句话定义

在厨房里同时检验机器人有没有完成任务，以及它有没有让人更忙、等得更久。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| HRC | Human–Robot Collaboration | 人机协作 |
| H-R | Human–Robot Team | 一人一机执行任务的试验组 |
| H-H | Human–Human Team | 两人协作执行同一任务的对照组 |

## 为什么重要

机器人把自己的子任务做完，并不代表它替人省了时间。厨房共享空间中的挡路、接触、停等和返工，会让高完成率掩盖较差的协作。

## 方法与核心原理

五类多步任务比较单人、双人与人机组；仿真区分是否计入推理时间，并对照能否通信。按工作贡献、拖延、响应和团队效率拆解结果，不以完成率替代协作质量。

```mermaid
flowchart TD
  N0["厨房目标和双人角色"] --> N1
  N1["并行行动及可选沟通"] --> N2
  N2["记录完成与等待"] --> N3
  N3["按单人及双人基线比较"]
```

## 评测与对比

表 3 的仿真中，无通信、忽略延迟的 π0.5 配置可达 100% 完成，团队效率仍为 −0.36（单人基线 0）；附录表 12 的真机设置中，多项组合完成率也为 100%，但团队效率为负。

### 原文补充核对

真机同一平台，人工遥操作和自主 π0.5 均 100% 完成，前者团队效率 +0.69、贡献 27.6%，后者分别 −0.23、0%。40 个匹配的前沿代理×任务×通信条件里，真机有 39 个团队效率低于单人基线。附录 E 只有五名团队内部参与者；真机在模型调用期间保持当前姿态，延迟感知仿真仍继续执行已接受的动作，因此两者的延迟机制不能视为完全一致。

## 结论

**协作验收同时看任务完成和团队净收益，后者以同一任务的单人表现为基线。**

1. 同时记录人等待的时间、机器人完成的子任务和团队效率。完成率相同的两种方案可能给人带来不同的工作负担。
2. 用同平台遥操作给机器人能提供多少帮助设参照。本文真机中，遥操作和自主 π0.5 的完成率均为 100%，团队效率分别为 +0.69 和 −0.23。
3. 分组报告通信与延迟条件，并写明推理等待时机器人如何执行。论文的真机保持当前姿态，延迟感知仿真可继续执行已接受的动作。

## 工程实践

保留任务、种子与人员配置，用同种子的单人与双人参考回合给人机试验评分。

## 源码运行时序图

下图对应 README 的论文指标评分命令 `python -m cooke.evaluation.hrc_metrics`，输入是已经记录的回合。[固定版本的评分入口](https://github.com/worv-ai/COOK-E/blob/96de6290107e0ea63ae6a5facb1bf36d11db1512/cooke/evaluation/hrc_metrics/__main__.py)

```mermaid
sequenceDiagram
  participant CLI as hrc_metrics.__main__
  participant Logs as 回合记录与同种子参考
  participant Score as score_one
  participant Eff as Efficiency.score
  CLI->>Logs: 读取 run_dirs 和 refs
  CLI->>Score: 传入任务与种子
  Score->>Logs: 检查 episode.json 和有效性
  opt 回合有效并请求 S 或 B
    Score->>Eff: 计算团队效率和人的负担
    Eff-->>Score: 返回 S 和 B
  end
  Score-->>CLI: 返回回合状态和请求的有效指标
  CLI->>Logs: 按参数写出 JSON 或 TSV
```

## 局限

真机按每任务三次试验，策略结果会受伙伴、协议和网络影响；不能解读为一切人机合作都比单人差。

## 关联页面

- [Embodied Agent Benchmarking](../methods/embodied-agent-benchmarking.md)
- [Ai Benchmark Evaluation](../methods/ai-benchmark-evaluation.md)
- 多人任务的成功率需配合等待、贡献和团队效率来解释。参见[具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)。

## 参考来源

- [项目页](https://worv-ai.github.io/COOK-E/) · [作者实现与 MIT 许可说明](https://github.com/worv-ai/COOK-E#license)


- [原文与源码核对记录](../../sources/papers/paper-cook-e.md)

## 推荐继续阅读

- 从指标定义读到表 5 和附录 E，核对基线、通信条件与真机样本数。[作者原文 v1](https://arxiv.org/abs/2612.27404v1)
