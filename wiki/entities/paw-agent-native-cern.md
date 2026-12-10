---
type: entity
project_id: paw-agent-native-cern
project: https://pokeandwiggle.com/blog/agent-native-cern-of-ai-robotics
tags: [poke-and-wiggle, robotics, evaluation, technical-blog]
status: complete
updated: 2026-12-01
summary: "Poke & Wiggle 将数据、训练与带人工复位和标注的真机评测接入智能体实验工作流，并用 DSD 案例展示复现偏差。"
original:
  - ../../sources/blogs/paw-agent-native-cern.md
sources:
  - ../../sources/blogs/paw-agent-native-cern.md
  - ../../sources/repos/paw-paper-replications.md
related:
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ../methods/coding-agent-verification-loops.md
  - ../methods/robot-agent-harness.md
---
# Chapter 2: Towards an Agent-Native CERN of AI Robotics · 智能体与真机复现实验

## 一句话定义

Poke & Wiggle 将数据、训练与带人工复位和标注的真机评测接入智能体实验工作流，并用 DSD 案例展示复现偏差。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| API | Application Programming Interface | 申请数据、训练和真机评测的接口 |
| CLI | Command-Line Interface | 借 Poker 能力编排实验的命令行入口 |
| DSD | Direction-Scale Decomposition | 将动作增量分解为方向与尺度的复现案例 |
| BIN | Binning | 将连续动作分桶的对照方法 |
| AP | Average Progress | 每回合完成子任务的平均比例 |

## 为什么重要

能启动一批真机作业还不够。比较方法前，需要判断复现是否改动了论文主张所依赖的条件；本章把这种判断问题与机器人执行、人工复位和标注成本分开。

## 核心原理

- Agent 在隔离工作区读论文、选 3–5 个适配任务、生成数据切片并实现方法；Poker 用 CLI 连接采集、训练、模型登记、推理与评估作业。工位人员仍参与采集、复位、质量控制与子任务标注。
- 平台通常为每个任务训练方法和基线各一份，单配置约 30 个真机回合，每篇约 180–300 回合；同初始布局适合对 SR 用 McNemar 检验，对过程指标考虑配对置换，另报 95% 区间。
- DSD 初次把 BIN 的归一化区间放宽到 0.1/99.9 分位后未见增益；恢复 1/99 分位裁剪并重训基线后，团队报告 SR 增益 13.3 个百分点，AP 差异未达到显著。作者修订明确：DSD 方向损失的加权不同，原作者未观察到相似的放宽效应，不能归因到裁剪本身。

```mermaid
flowchart TD
    P["限定要复现的主张"] --> A["对照原文和作者源码"]
    A --> T["选任务与数据切片"]
    T --> R["本地测试与人工审查关键偏差"]
    R --> C["训练方法与基线"]
    C --> E["真机同场景配对与人工标注"]
    E --> S["报告 SR、AP、区间、实现偏差"]
    S -->|存在实质偏差| R
```

## 工程实践

先按 [编码智能体验证闭环](../methods/coding-agent-verification-loops.md) 定义阻塞偏差，再按 [机器人 Agent Harness](../methods/robot-agent-harness.md) 划分权限。公开 DSD 分支的 `configs/florence_bin_q01.json` 明示 1/99 分位与裁剪语义；`train/__main__.py` 解析数据与预设，`inference/serve.py` 加载 LeRobot checkpoint 对接策略请求，`inference/validate.py` 使用记录观测验证 gRPC 结果。

## 源码运行时序图

注：`pokeandwiggle/papers-public @ 6f4cc12` 默认主分支仅为索引表，各独立研究的复现代码分布于 `papers/*` 主题分支；下图对应公开 DSD 实验分支的本地训练和推理入口，不假设 Poker 人机调度接口也已开源。

```mermaid
sequenceDiagram
    participant E as 实验编排端
    participant T as train 模块
    participant P as inference.serve
    participant V as inference.validate
    E->>T: 选择预设和本地数据导出
    T-->>E: LeRobot checkpoint 与 serving metadata
    E->>P: 加载 checkpoint
    V->>P: 发送录制的观测和策略请求
    P-->>V: 返回动作块
    V->>V: 检查维度、动作语义和契约
```

## 局限与风险

作者先筛选效应量和训练成本较合适的论文，固定十个桌面任务，不让 Agent 自行新增；不涵盖任意任务或在线 RL。审查智能体发现实现偏差不代表主智能体会修正，涉及动作表示和数据过滤时应让人决定是否发长作业。公开有实验分支和轨迹，不含完整平台、工位服务与全过程重跑条件。

## 关联页面

- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 在认知/预测/策略与 sim↔real 校准四层体系中定位智能体驱动的真机配对复现评测。
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)
- [机器人 Agent Harness](../methods/robot-agent-harness.md)
- [第 1 章：配对真机评测](paw-reality-check.md) · [第 3 章：代码技能对比](paw-agentic-robotics-fable.md)

## 参考来源

- [第 2 章官方原文](../../sources/blogs/paw-agent-native-cern.md)
- [复现实验代码归档与核对范围](../../sources/repos/paw-paper-replications.md)

## 推荐继续阅读

- [官方复现门户](https://pokeandwiggle.com/research-replication)
- [固定提交的 DSD 实验实现](https://github.com/pokeandwiggle/papers-public/tree/9181f45e3520cf6889523e0e68d34a9d36549a41)
- [公开实验 Agent 轨迹](https://huggingface.co/datasets/pokeandwiggle/ai-scientist-trajectories)
