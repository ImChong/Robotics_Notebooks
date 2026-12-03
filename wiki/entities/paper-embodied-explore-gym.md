---
type: entity
project_id: embodied-explore-gym
arxiv: "2611.36464"
code: https://github.com/NJU-LINK/EmbodiedExploreGym
project: https://nju-link.github.io/EmbodiedExploreGym.github.io/
status: complete
updated: 2026-12-02
tags: [paper, benchmark, agent, navigation]
summary: "将主动探索、状态记忆与任务完成放在同一 UnrealZoo 回合中评测；仿真工具负责路径落地，而非由模型输出底层控制量。"
original:
  - ../../sources/papers/embodied_explore_gym_arxiv_2611_36464.md
sources:
  - ../../sources/papers/embodied_explore_gym_arxiv_2611_36464.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/ai-benchmark-evaluation.md
  - ../tasks/vision-language-navigation.md
  - ./paper-embodied-playground.md
---

# EmbodiedExploreGym：以探索、交互和记忆评测具身任务 | EmbodiedExploreGym: Completing Embodied Tasks through Exploration, Interaction, and Memory

## 一句话定义

将主动探索、状态记忆与任务完成放在同一 UnrealZoo 回合中评测；仿真工具负责路径落地，而非由模型输出底层控制量。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| MLLM | Multimodal Large Language Model | 多模态任务规划器 |
| SR | Success Rate | 完整任务成功率 |
| SCR | Subtask Completion Rate | 子任务完成率 |

## 为什么重要

任务给出可用工具、初始信息和成功条件。智能体用第一人称图像询问场景、调用导航和交互工具，再根据轨迹及最终报告评分。把任务成功率和里程碑完成度拆开，可以识别“找到了线索但没有用对”与“根本没找到”。

## 核心机制与流程

```mermaid
flowchart LR
    A["任务与初始观测"]
    B["模型选工具"]
    C["仿真执行与反馈"]
    D["轨迹和报告评分"]
    A --> B --> C --> D
```

## 源码运行时序图

按 [固定提交的入口](https://github.com/NJU-LINK/EmbodiedExploreGym/blob/66c08859092ebb30e04e35cfd54f83611ae10fcd/src/embodied_explore_bench/run.py) 和公开运行文档核对；未运行整套评测。

```mermaid
sequenceDiagram
    participant U as 操作者
    participant C as eeb-run
    participant E as UnrealZoo 任务运行器
    U->>C: 选择样例或评测配置
    C->>C: 读取任务清单并准备独立输出
    C->>E: 传入当前运行配置
    E-->>C: 交互循环记录轨迹与报告
    C-->>U: eeb-evaluate 读取结果并计算指标
```

## 实验与评测

11 个室内外场景、12 类任务共 307 项，12 个多模态模型中 Gemini-4-Argon 的任务成功率为 67.43%，子任务完成率为 78.91%（表 2）。实验另拆分长时记忆、失败反馈和初始空间信息；这些并非真机结果。

## 与其他工作对比

[对照：Embodied Playground](paper-embodied-playground.md)。与 Embodied Playground 同样关注长程规划，但本工作强调探索中发现的信息能否贯穿回合，工具代管空间计算与路径执行。两者不共享场景、动作接口或任务口径，不直接比较成功率。

## 工程实践

复现时锁定任务 ID、场景版本、工具预算和评分规则；保留失败前的工具日志及轨迹，分开重放导航约束与语义报告评分。

## 局限与风险

路径规划和执行由环境提供，无法验证低层碰撞规避或电机控制。学术代码可查看，仓库根目录未见统一许可证，不应把公开可读等同于可自由再分发。

## 结论

适合用来诊断智能体何时丢失任务上下文。若目标是评估机器人本体，应把同一高层任务接到受约束的控制栈，并另外计量执行失败。

## 关联页面

- [机器人智能体框架](../methods/robot-agent-harness.md)
- [基准评测](../methods/ai-benchmark-evaluation.md)
- [视觉语言导航](../tasks/vision-language-navigation.md)
- [具身大模型评测基准选型闭环](../overview/hub-embodied-eval-benchmark.md)

## 参考来源

- [原文与核对归档](../../sources/papers/embodied_explore_gym_arxiv_2611_36464.md)
- [arXiv 摘要](https://arxiv.org/abs/2611.36464v1) · [PDF](https://arxiv.org/pdf/2611.36464v1) · [原文 HTML](https://arxiv.org/html/2611.36464v1) · [项目主页](https://nju-link.github.io/EmbodiedExploreGym.github.io/) · [作者源码](https://github.com/NJU-LINK/EmbodiedExploreGym) · [官方数据](https://huggingface.co/datasets/NJU-LINK/EmbodiedExploreBench)

## 推荐继续阅读

- [Embodied Playground](paper-embodied-playground.md)
