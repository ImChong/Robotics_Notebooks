---
type: "entity"
title: "LoopEngine：从部署轨迹递归改进通用机器人策略 | LoopEngine: Recursive Self-Improvement of Generalist Robot Policies from Deployment Rollouts"
project_id: "loopengine"
arxiv: "2612.06147"
venue: "arXiv:2612.06147v1"
project: "https://bofangjia.github.io/LoopEngine/"
code: "https://github.com/BofangJia/LoopEngine"
tags: ["paper", "ntu", "fudan", "bupt", "nus", "tsinghua", "post-training", "robot-learning"]
status: "complete"
updated: "2026-12-05"
related: ["../concepts/data-flywheel.md", "../methods/policy-optimization.md", "../methods/robot-policy-learning.md"]
original: ["../../sources/papers/loopengine_arxiv_2612_06147.md"]
sources: ["../../sources/papers/loopengine_arxiv_2612_06147.md", "../../sources/sites/loopengine-project.md", "../../sources/repos/loopengine-official.md"]
summary: "只用部署回合的二值结果，先在成功回合做自模仿，再以跨轮相对结果学习正负反馈。"
---

# LoopEngine：从部署轨迹递归改进通用机器人策略 | LoopEngine: Recursive Self-Improvement of Generalist Robot Policies from Deployment Rollouts

## 一句话定义

LoopEngine 让已经可运行的策略用自身成功与失败回合反复改进，不额外训练价值模型，也不为失败回合写连续质量分数。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| SFT | Supervised Fine-Tuning | 初始策略基于示范的监督微调 |
| FPO | Flow Policy Optimization | 流匹配策略更新的比率代理 |
| EMA | Exponential Moving Average | 每轮最终采用的滑动平均策略 |
| VLA | Vision-Language-Action | 视觉语言动作模型 |

## 为什么重要

只模仿已成功回合会偏向策略已有能力；直接丢掉失败回合，也就丢掉了在哪些初始条件仍能改进的信息。LoopEngine 让成功与失败分工，而不用给每条轨迹附加稠密奖励。

## 核心机制

按相同任务与初始条件分组采样，只标成功或失败。阶段一只模仿成功回合；阶段二将每回合结果与同组其余当前回合及上一轮同条件结果均值作比较，只使用优势非零的决策。上一轮提供参照，当某一轮全成功或全失败但与上一轮不同，反馈仍可非零。两阶段用裁剪的流匹配比率代理和以各阶段起点为中心的速度空间信任域；阶段二结束后发布 EMA 策略做下一轮部署。

## 项目流程图

```mermaid
flowchart TD
    A[当前策略与初始条件] --> B[部署收集分组回合]
    B --> C[按任务判定二值结果]
    C --> D[成功回合自模仿]
    C --> E[同条件当前与上一轮估计相对优势]
    D --> F[第二阶段裁剪更新]
    E --> F
    F --> G[保存 EMA 策略]
    G --> A
```

## 实验与评测

| 设置 | 作者报告 |
| --- | --- |
| LIBERO 仿真 | π0.5 95.6% → 99.7%（10 轮），不是某一轮的训练回合成功率。 |
| AgileX PiPER 四项实体任务 | 两轮后，π0.5 单任务策略等权平均由 70.0% 至 95.0%，每任务每设置 20 次评测；新摆放分布从 33.8% 至 80.0%。 |
| Franka 四项实体任务 | 表 3 三种子、每种子 50 次；SFT 均值 48.2% → 72.0%，同表 Q-Planning 57.8%。 |

## 源码运行时序图

以[官方固定版本](https://github.com/BofangJia/LoopEngine/tree/f40f7b5bf3361dbba9fe54e4c556f29e258fe302)的仿真入口为准；这不是论文的真机部署脚本。

```mermaid
sequenceDiagram
    participant E as loopengine.loop
    participant R as rollout.run_jobs
    participant W as benchmark workers
    participant T as loopengine.train
    participant A as advantage.plan_round
    participant K as 仿真检查点目录
    loop 每轮及独立评测
        E->>R: 构建 collect 和 eval 作业
        R->>W: 启动策略服务与仿真 worker
        W-->>E: 写回采集轨迹与独立评测摘要
        E->>T: 传入本轮及上一轮 collect 路径
        T->>A: 生成成功行和非零优势决策行
        A-->>T: 返回两阶段批次与权重
        T->>K: 两阶段训练后写 EMA 参数及 train.json
        K-->>E: 更新下一轮 policy 路径和 step
    end
```

## 工程实践

公布 OpenPI 的初始 SFT 检查点、初始条件分组、采集和评测种子；仓库的 eval 只写评测，不进入后训练数据。保留当前轮完整采集与上一轮条件键可以复核组内优势。公开 Python 实现已验证 CLI 帮助及四组 NumPy 逻辑断言（混合标签、跨轮恢复信号、同标签零优势、分离成功与优势决策行）；未运行后训练、仿真或机器人。

## 局限与风险

方法要求每轮能得到可靠任务级标签，并重复相近起始条件；全为同结果且上一轮也一致时，相对阶段没有信息。论文真机仍用人工布置并从每任务 100 条示范做起步；不是无示范或无人值守自我训练。公开仿真实现与权重不等于实体环境、数据、Long-WAM 权重和真机控制套件均发布。

## 对比

相较依赖专家动作的 DAgger 或学习 Q 模型的 Q-Planning，LoopEngine 只用策略自己的任务结果；代价是需要重放分组初始条件及高可信二值评估。

## 结论

部署数据的价值取决于能否明确哪些失败与可比成功来自同一条件。

- 分开评估学习阶段与独立运行；不要用训练成功率代替。
- 回看上一轮有助于恢复混合参照，但无法消除彻底无成功或错误标注带来的问题。
- 真机实验应先复核初始条件、成功规则、重置成本和人工参与。

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 机构 | 南洋理工大学；复旦大学；北京邮电大学；新加坡国立大学；清华大学 |
| 作者 | Bofang Jia、Runxu He、Xinyang Song 等 |
| 原文 | [arXiv:2612.06147v1](https://arxiv.org/abs/2612.06147v1) |

## 关联页面

- [数据飞轮](../concepts/data-flywheel.md)
- [策略优化](../methods/policy-optimization.md)
- [机器人策略学习](../methods/robot-policy-learning.md)

## 参考来源

- [LoopEngine: Recursive Self-Improvement of Generalist Robot Policies from Deployment Rollouts 原文归档](../../sources/papers/loopengine_arxiv_2612_06147.md)
- [loopengine 项目页归档](../../sources/sites/loopengine-project.md)
- [loopengine 源码归档](../../sources/repos/loopengine-official.md)

## 推荐继续阅读

- [作者项目与真机结果](https://bofangjia.github.io/LoopEngine/)
- [仿真源码](https://github.com/BofangJia/LoopEngine)
- [仿真检查点合集](https://huggingface.co/collections/bofang1227/loopengine)
