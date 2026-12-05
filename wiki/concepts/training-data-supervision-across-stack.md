---
type: concept
tags: [training-data, post-training, synthetic-data, distillation]
status: complete
updated: 2026-12-05
summary: "训练数据设计先明确样本单位、监督来源和验收证据；预训练语料、教师示范和可交互任务不可直接互换。"
original:
  - ../../sources/blogs/jiaxin_zhang_where_training_data_comes_from.md
sources:
  - ../../sources/blogs/jiaxin_zhang_where_training_data_comes_from.md
related:
  - ./embodied-data-cleaning.md
  - ./data-flywheel.md
  - ../entities/paper-agentic-data-curation.md
---

# 训练数据从哪里来：合成、验证与蒸馏

**英文：** Where Training Data Comes From: Synthesis, Verification, and Distillation Across the Training Stack

## 一句话定义

Jiaxin Zhang 用一个问题串起语言模型训练的各阶段：**一个样本是什么，凭什么知道它能提供所需的监督？** 同一条记录可能适合预训练，却不够支撑动作模仿或任务验收。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CPT | Continual Pre-Training | 在基座上继续训练，调整领域或上下文分布 |
| SFT | Supervised Fine-Tuning | 用固定示范或答案做监督微调 |
| RLVR | Reinforcement Learning with Verifiable Rewards | 用可核查的结果为采样轨迹打分 |
| KL | Kullback–Leibler Divergence | 比较教师和学生的预测分布；方向与采样分布都重要 |

## 为什么重要

增大合成样本量不会自动补足新知识、任务覆盖或验收信号。对机器人也是如此：逼真的视频可能是视觉训练素材，但未必包含时间对齐的动作；完成的轨迹能用于模仿，但还不足以证明策略会恢复或能在新场景稳定运行。

## 核心原理

| 阶段 | 典型样本 | 验收重点 |
|---|---|---|
| 预训练 | 文档或 token | 来源、重复、语料分布与下游相关性；不是逐条事实背书 |
| 中期训练 | 面向领域或长上下文的数据包 | 新能力与旧能力一起测；区分语料配比、重复次数与训练日程 |
| SFT / 冷启动 | 指令、示范过程与答案 | 先排掉错误示范，再提升覆盖；风格迁移不等于能力迁移 |
| RLVR | 目标及其校验器 | 检验误判和任务难度；固定训练答案不等同于策略自己的采样 |
| Agentic RL | 环境、任务规格、评分细则 | 从可重复环境状态核查结果，保留验证轨迹及失败例 |
| 部署与持续学习 | 有版本记录的会话或回合 | 回归、漂移、隐私和不随训练回流的留出数据 |

- **合成与验证分开。** 生成器可以扩写、重标或提议新场景，但不应独自证明产物可靠。先测候选池的覆盖与正确性，再看通过筛选后的下游收益；静态校验精度可能与策略训练结果不同向。
- **蒸馏取决于能拿到什么。** 如果只能读教师的回答，就不假装拥有其完整概率分布。固定教师示范是低成本起点；学生在自己的轨迹分布上反复遇到错误时，再评估 on-policy 纠正的代价和收益。
- **防污染要追踪整条链路。** 文本去重只能查一部分重叠，改写、教师来源、训练轮次、日志回流和运行时检索都可能让留出集失去独立性。

```mermaid
flowchart LR
  Stage["确定目标阶段与样本单位"] --> Collect["从人、教师或环境获取候选"]
  Collect --> Gate["独立核查正确性和覆盖"]
  Gate --> Version["记录来源、版本与训练用途"]
  Version --> Train["训练或策略更新"]
  Train --> Eval["固定留出集与独立状态验收"]
  Eval --> Audit["比较训练评分与下游表现"]
  Audit --> Gate
```

## 工程实践

以下是将文章框架迁移到机器人数据工程的建议，不是原文的真机实验。

1. 先写三栏样本契约：观测与动作字段、成功/失败证据、预期下游训练用途。例如插销任务记录目标位姿、插入深度、接触信号和干预次数，不把视觉中看似就位判为成功。
2. 在扩大采集前，用已知成功与失败的回合检验校验器。将失败轨迹单列用于诊断、评分或恢复训练，不与成功模仿轨迹混为一谈。
3. 对真实、合成及重标轨迹记录父样本 ID、场景/物体版本和校验器版本。先按原始物体与场景分组切分，再扩增，避免同源轨迹进训练与验证两侧。
4. 做等预算对照：留一组真实数据基线，再分开测新的来源与筛选规则；一起报告留出任务成功率、人工干预、无效回合和数据开销。

源码运行时序图：**不适用**（本文是资料综述，不是公开的端到端实现）。

## 局限与风险

文章讨论的是语言模型，给出的数据规模、蒸馏阈值和成本来自不同工作与协议，不能直接作为机器人的采集配方。验证器或仿真状态可能同样漏掉力、碰撞与长程恢复；环境验收通过也不等于真机安全或跨具身迁移成立。评测质量应在自己的任务分布上验证，不以一个自动分数替代独立复核。

## 关联页面

- [具身数据清洗](./embodied-data-cleaning.md)：如何把来源、对齐、轨迹有效性变成质量门槛。
- [数据飞轮](./data-flywheel.md)：把部署反馈、训练和留出评估接成可追溯循环。
- [Agentic Data Curation](../entities/paper-agentic-data-curation.md)：把失效定位到任务节点，再有针对性地更新机器人示教数据。

## 参考来源

- [Jiaxin Zhang 中文原文与英文版归档](../../sources/blogs/jiaxin_zhang_where_training_data_comes_from.md)

## 推荐继续阅读

- [On-Policy Distillation of Language Models](https://arxiv.org/abs/2306.13649)：作为区分固定教师数据和学生自身采样的研究入口。
