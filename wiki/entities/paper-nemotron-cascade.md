---
type: entity
project_id: nemotron-cascade
tags: [paper, nvidia, reinforcement-learning, llm, reasoning, post-training]
status: complete
updated: 2027-01-02
arxiv: "2512.13607"
project: "https://huggingface.co/collections/nvidia/nemotron-cascade"
summary: "Nemotron-Cascade 从 Qwen3 Base 起，以多阶段 SFT 和按领域接续的 on-policy GRPO 做后训练；8B 支持逐轮切换思考与直接答复。"
original: ../../sources/papers/nemotron-cascade-arxiv-2512-13607.md
sources:
  - ../../sources/papers/nemotron-cascade-arxiv-2512-13607.md
  - ../../sources/models/nemotron-cascade.md
related:
  - ../methods/reinforcement-learning.md
  - ../methods/ai-benchmark-evaluation.md
authors:
  - "Boxin Wang"
  - "Chankyu Lee"
  - "Nayeon Lee"
  - "Sheng-Chieh Lin"
  - "Wenliang Dai"
  - "Yang Chen"
  - "Yangyi Chen"
  - "Zhuolin Yang"
  - "Zihan Liu"
  - "Mohammad Shoeybi"
  - "Bryan Catanzaro"
  - "Wei Ping"
---

# Nemotron-Cascade：将级联强化学习扩展到通用推理模型 / Nemotron-Cascade: Scaling Cascaded Reinforcement Learning for General-Purpose Reasoning Models

> 署名核对（2027-01-02）：[arXiv:2512.13607v2 作者元数据](https://arxiv.org/abs/2512.13607v2)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

把任务域差异很大的语言模型后训练拆成连续阶段，每阶段复用上一阶段的模型权重，单独安排数据、奖赏、反馈延时和训练预算。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SFT | Supervised Fine-Tuning | 用已整理的示范答案监督训练 |
| GRPO | Group Relative Policy Optimization | 利用一组采样结果的相对奖励更新策略 |
| RLHF | Reinforcement Learning from Human Feedback | 对齐偏好后再逐域精炼 |
| RLVR | Reinforcement Learning with Verifiable Rewards | 用可验证结果提供奖励信号 |
| LCB | LiveCodeBench | 竞赛编程评测 |
| SWE | Software Engineering | 软件工程任务域 |

## 为什么重要

做通用推理后训练时，短答偏好、数学判分和编程执行的反馈成本很不一样。拆阶段可分别调节长度和资源，但前一阶段能力是否保留仍需用独立评测验证。这是对[强化学习训练组织](../methods/reinforcement-learning.md)的案例，不是视觉或机器人控制结果。

## 核心原理

1. 多阶段 SFT 建立各类能力；对 8B 双模式，为同类提示提供思考与直接作答的监督。
2. 依次接续偏好对齐、严格指令遵循、数学、竞赛代码和软件工程 RL。论文使用严格 on-policy 的 GRPO；用阶段专属采样与验证条件，不将异质领域混入同一批训练。
3. 双模式模型在 RLHF 中按批次配比两个模式；推理时由同一 8B 检查点接受当前轮次模式，而非路由到两个模型。

## 流程总览

```mermaid
flowchart LR
  Base["Qwen3 Base"] --> Sft["多阶段 SFT"]
  Sft --> Pref["RLHF 偏好对齐"]
  Pref --> Instr["指令遵循 RL"]
  Instr --> Math["数学 RL"]
  Math --> Code["竞赛编程 RL"]
  Code --> Swe["软件工程 RL"]
  Swe --> Checkpoint["保留统一版或专用思考版"]
```

## 工程实践

对选型或复现，先固定模型版本、评测框架和输出预算。记录双模式开关与推理开销，并在每个新阶段复测已有任务域；不能只看最后一个领域提升。训练数据和权重许可分开检查。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 英伟达（NVIDIA） |
| 报告 | [arXiv:2512.13607v2](https://arxiv.org/abs/2512.13607v2)，2026-03-27 修订 |
| 对象 | Qwen3-8B-Base / Qwen3-14B-Base 的后训练，不是 Cascade 2 |
| 发布 | [官方模型和数据合集](https://huggingface.co/collections/nvidia/nemotron-cascade) |

## 模板运行时序

```mermaid
sequenceDiagram
  autonumber
  participant App as 应用
  participant Tok as Transformers tokenizer
  participant Template as 官方 8B 聊天模板
  participant Model as 同一 8B 检查点
  App->>Tok: apply_chat_template 并设置 enable_thinking
  Tok->>Template: 传入角色消息与模式开关
  Template-->>Tok: 当前用户轮注入模式标记
  Tok-->>App: 生成模型输入前缀
  App->>Model: 用对应前缀生成回复
  Model-->>App: 返回生成文本
```

源自官方模型卡和固定版本模板，只画公开推理契约；不是专用 Cascade RL 训练调用图。未运行权重。

## 实验与评测

按 v2 表 1 口径，8B 双模式与 14B-Thinking 在 LCB v6 分别为 71.1% 与 74.6%；14B 的 63.1% 是该模型在表 2 的 SFT 起点（提升 11.5 个百分点）。SWE-bench Verified 的 Agentless 报告数为 37.2% 与 43.1%，测试时扩展列则为 43.6% 与 53.8%，不是同一次采样协议。按[基准评估](../methods/ai-benchmark-evaluation.md)的口径拆分模型与推理预算。

## 结论

将异质任务分阶段优化可降低训练编排复杂度；是否改善通用性要靠分域复测。

- 把 8B 同一权重的双模式与单独的 8B/14B-Thinking 区分。
- 固定采样及测试时计算预算，再比较基础检查点和扩展开销。
- 公开材料包含权重、数据和训练细节，但本次未核实全部训练阶段的独立端到端实现。

## 对比与局限

14B 在所列竞赛编程基准中超过 SFT 教师 DeepSeek-R1-0528，不代表所有推理项目都超过教师。表 1 中 14B 的 BFCL V3 工具调用分数为 67.5%，低于所列 Qwen3-14B 的 70.4%；不同代理框架的 SWE 数字不应直比。论文观察到早期领域多能保留，不保证在奖励冲突或改变训练顺序时没有遗忘。

## 关联页面

- [强化学习](../methods/reinforcement-learning.md)
- [AI 基准评估](../methods/ai-benchmark-evaluation.md)

## 参考来源

- [论文 v2 及附录](../../sources/papers/nemotron-cascade-arxiv-2512-13607.md)
- [官方模型、模板与数据](../../sources/models/nemotron-cascade.md)

## 推荐继续阅读

- [NVIDIA 的 Nemotron-Cascade 官方发布合集](https://huggingface.co/collections/nvidia/nemotron-cascade)
