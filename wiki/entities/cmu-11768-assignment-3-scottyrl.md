---
type: entity
project_id: cmu-11768-assignment-3-scottyrl
code: https://github.com/cmu-agents/assignment-3
tags: [course, cmu, ai-agent, rl]
status: complete
updated: 2026-12-26
summary: "ScottyRL 教学起步框架，使用 Qwen3.5-4B LoRA，学习 token 轨迹拼接、同步与异步 GRPO、重要性比与策略版本。"
original:
  - ../../sources/repos/cmu-11768-assignment-3.md
sources:
  - ../../sources/repos/cmu-11768-assignment-3.md
related:
  - ../methods/ai-benchmark-evaluation.md
  - ./cmu-11768-ai-agents.md
  - ../methods/reinforcement-learning.md
---

# CMU 11-768 Assignment 3 · ScottyRL 智能体强化学习

## 一句话定义

ScottyRL 教学起步框架，使用 Qwen3.5-4B LoRA，学习 token 轨迹拼接、同步与异步 GRPO、重要性比与策略版本。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| GRPO | Group Relative Policy Optimization | 组相对策略优化 |
| PPO | Proximal Policy Optimization | 裁剪策略目标 |
| IW | Importance Weighting | 重要性比校正 |
| LoRA | Low-Rank Adaptation | 低秩适配 |
| TITO | Token-In Token-Out | 直接保留 token ID |

## 为什么重要

区别“训练一个 LLM agent”和“只调用 Agent”：记录真实采样 token、计算组内相对优势、按策略版本控制异步 rollout 陈旧度。对机器人离线和在线 RL 工程的共通价值是采样与优化解耦，以及严格记录策略版本及状态新鲜度，不代表可直接用于连续扭矩控制。

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | 卡内基梅隆大学（Carnegie Mellon University） |
| 公开仓库 | [assignment-3](https://github.com/cmu-agents/assignment-3) · [指导](https://github.com/cmu-agents/assignment-3/blob/88d1b1fa2aea58938d6d251847ce5559c4ac6558/ASSIGNMENT.md) |
| 框架 | ScottyRL；Qwen/Qwen3.5-4B、LoRA rank 32、Tinker SDK 0.24.0，可配置自托管兼容服务 |
| 环境 | Number Search（50,000 train、1,000 val），TextCraft-Synth（852 train、213 medium val、136 hard val） |
| 训练目标 | REINFORCE 或 mean-only GRPO，loss 独立选择 IS、PPO 或 cross entropy |

## 流程总览

```mermaid
flowchart LR
  P["采样策略及版本"] --> R["环境中多次 rollout"]
  R --> T["精确 token 与采样 logp"]
  T --> G["组回报减均值"]
  G --> S["按前缀拼接并遮罩"]
  S --> Q["同步批次或异步有界队列"]
  Q --> V["陈旧版本过滤"]
  V --> U["优化与记录 IW/梯度"]
  U --> P
  P --> E["固定快照留出评测"]
```

每段 n 个 token 的训练 targets 对齐 n−1 个位置，`target[j] = tokens[j+1]`；观测或模板内容只参与上下文，不能作为模型采样动作计算策略损失。模板保留精确前缀才可以拼接。GRPO 优势是 r 减组均值、不除标准差，相同回报组无信号，整个 batch 都无序列时跳过优化并保持 policy version。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant S as "scripts/train_async.py"
  participant A as "AsyncGRPOTrainer"
  participant R as "rollout_worker / run_episode"
  participant Q as "bounded asyncio.Queue"
  participant T as "TinkerSession"
  S->>A: train
  A->>T: publish_policy / new_sampling_client
  T-->>A: 采样快照及版本
  par rollout worker
    A->>R: 捕获 policy/version
    R->>R: XMLToolCallAgent 与 env.step 循环
    R->>R: groups_to_batch 与 token 拼接
    R->>Q: GroupResult
  and learner
    A->>Q: collect_fresh_batch
    Q-->>A: 版本和序列
    A->>A: 过滤陈旧组
    A->>T: train_step / submit_update
    T-->>A: 优化结果与诊断
    A->>T: 发布新快照
  end
  A->>A: 在独立快照评估并记录
```

`generate_group`、`rollout_worker`、`collect_fresh_batch`、`submit_update` 等方法在起步代码中是 TODO；图明确为作业接口规定的完成后流程。给定 `run_episode`、`TokenSequence`、`TinkerSession.train_step` 与快照基础设施已核对，不代表已成功训练。

## 实验配置与工程实践

| 实验 | groups / group size | 关键差别 |
|---|---|---|
| 同步 REINFORCE | 8 / 1 | 原始回报，importance_sampling |
| 同步 GRPO | 8 / 8 | PPO |
| 异步 GRPO | 8 / 8 | 8 workers、queue16、max_staleness2 |
| 小组消融 | 8 / 2 | 检查退化组比例 |
| IW 消融（两组） | 8 / 8 | stale4，PPO 对 weighted cross entropy |
| TextCraft | 16 / 8 | 32 workers、queue16、stale4、thinking on |

七份 YAML 均为 50 learner iterations，评测每 10 轮、50 任务各 4 rollout；不是作者报告的训练成功率。版本增加仅对应确实发生 optimizer 更新，评测快照和日志也应对应实际策略。Tinker 将 mask 后的优势按整个 batch action-token 总数 T 缩放 1/T；这与固定的单条生成预算常量不同。采样训练不同版本时，当前 token 重要性比不是完整状态分布校正。

训练先从成本低的 Number Search 做对齐检查，监控 success/pass@k、梯度、IW mean/max/std、退化组和 entropy、rollout/更新/等待的耗时。TextCraft 命中目标仍要调用 finish 才给 1，库存应按净增长核验。保存完整可恢复优化状态与 sampler-only 权重是两种产物。

## 局限与风险

这是教学骨架，六份核心文件有学生 TODO，不含完整训练结果或现成的最终策略。文档 ~$10/40min 和 ~$100/6–8h 是教学估算，不是实测或现价；未调用付费训练，没有发布权重，也未将 token 任务结论迁移到机器人真机。三个仓库均未发现明确 LICENSE。

## 关联页面

- [留出任务与智能体基准评测](../methods/ai-benchmark-evaluation.md)

- [CMU 11-768: AI Agents · 卡内基梅隆大学 AI 智能体](./cmu-11768-ai-agents.md)
- [强化学习](../methods/reinforcement-learning.md)
- [智能体机器人纵深路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [官方原始资料核对](../../sources/repos/cmu-11768-assignment-3.md)

## 推荐继续阅读

- [CMU 官方课程](https://www.cmu-agents.com/)
- [固定版本作业](https://github.com/cmu-agents/assignment-3/tree/88d1b1fa2aea58938d6d251847ce5559c4ac6558)
