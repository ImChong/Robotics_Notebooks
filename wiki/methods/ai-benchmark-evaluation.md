---
type: method
tags: [evaluation, benchmark, ai]
status: complete
updated: 2027-01-01
summary: "使用明确的数据、任务协议和指标比较模型或智能体的行为。"
sources:
  - ../../sources/blogs/wechat-deepblue-ai-iclr-2027-review-2026-12-13.md
  - ../../sources/sites/method-ai-benchmark-evaluation-primary-20261126.md
  - ../../sources/blogs/anthropic_demystifying_evals_ai_agents_2026-01-09.md
original:
  - ../../sources/sites/method-ai-benchmark-evaluation-primary-20261126.md
related:
  - ./finetuning-side-effect-audit.md
  - ../entities/cmu-11768-assignment-2-evaluation.md
  - ../entities/paper-acorn-targeted-review.md
  - ./embodied-agent-benchmarking.md
  - ../overview/hub-embodied-eval-benchmark.md
  - ../concepts/ai-agent-evaluation.md
  - ../entities/paper-movebench.md
---

# AI Model and Agent Benchmark Evaluation · AI 模型与智能体基准评测

## 一句话定义

预先规定输入、运行约束和判分方式，用可重放数据度量模型或智能体表现。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| AI | Artificial Intelligence | 鉴别评测对象是模型还是完整系统 |
| LLM | Large Language Model | 可按量表辅助开放输出评分 |
| CI | Continuous Integration | 自动运行固定回归集 |

## 为什么重要

同一任务可以得到正确文本、错误状态或正确状态但违规路径；只看一个结果或自报成功会掩盖问题。区分能力测试与回归测试，避免把低样本随机波动当成持续进步。

[Gemini 蒸馏服务](../entities/google-gemini-distillation-service.md) 是托管文本调优的例子：用同一留出集比较基座学生、蒸馏学生和教师，并将质量、耗时、成本分别汇报。

[大语言模型认知偏差论文与题库](../entities/paper-llm-human-like-cognitive-bias-patterns.md) 是静态推理题库的例子；题目正确率不能直接替代经过输入对照检验的偏差指标。

## 主要技术路线（核心机制）

固定模型、工具集、外部环境和调用预算，把资源限制也视为可比较条件。程序验证可测工件和最终状态，开放质量再用明确量表和人类抽查；同一任务重复尝试不跨 trial 继承状态。

```mermaid
flowchart LR
  N0["固定任务和验收口径"]
  N1["独立重置后多次运行"]
  N2["保存轨迹和最终状态"]
  N3["程序判分与人工抽查"]
  N4["分任务聚合并报告预算"]
  N0 --> N1
  N1 --> N2
  N2 --> N3
  N3 --> N4
```

## 工程实践

例如生成机器人数据质检报告：要求缺帧数量与已知标签比对、结果工件可读；将正常与异常 run 均纳入。报告通过率及分母、失败分类和耗时；若使用 pass@k 或 pass^k，写明 k 和 trial 采样方式。

[Mood Recognition 的网页交互评测](../entities/libraries-dev-mood-recognition.md) 是分母不能混用的例子：分别汇报预设障碍的检出次数与平静时间的误标占比，两者不能合并成一个准确率。

[DriveStreamBench](../entities/paper-drivestreambench.md) 则把流式告警的首次适时命中和负例全程静默分开计量。复用这类协议时，固定允许的输入时点与解析规则，不让后续正确响应掩盖首次误报。

## 局限与风险

训练集污染、任务覆盖偏窄和评分规则错位都可抬高分数。榜单值不是机器人部署验收；具身任务还需要控制相机、本体、动作接口和场景。

## 关联页面

- [微调副作用监测](./finetuning-side-effect-audit.md)：后训练前后配对回归，分开评估目标能力和非目标行为变化。

- [OmniEEG-Bench](../entities/paper-omnieeg-bench.md)、[EEG-Arena](../entities/paper-eeg-arena.md) 与 [MIND-EEG](../entities/paper-mind-eeg.md)：脑电跨受试者评估、先验标签和通道兼容性、预训练重叠、同架构控制与观察式跨模型比较；离线解码不能替代机器人闭环验收。

- [CMU 11-768 作业 2：MCC 与 Harbor 评测](../entities/cmu-11768-assignment-2-evaluation.md)

- [Game Autoresearch Bench](../entities/game-autoresearch-bench.md)：将研究算力、训练配方和留出评分分开评测。
- [MoveBench](../entities/paper-movebench.md)：运动健康教练中文 LLM 基准（arXiv:2610.26185），以细粒度 rubric、三评委加权与安全红线多数票清零评估开放式干预方案（与 Wan-Move 同名视频基准无关）。

- [可编辑上下文的语言模型](../entities/paper-context-language-models.md)
- [混合注意力层序与多语言](../entities/paper-multilinguality-hybrid-attention.md)
- [分块 KV 压缩的周期盲区](../entities/paper-periodic-weak-spots.md)
- [算力匹配的 MoE 循环层](../entities/paper-smelt.md)
- [可变宽度 Transformer](../entities/paper-variable-width-transformers.md)
- [兼顾分类与检索的编码器](../entities/paper-ultrabert.md)
- [多模态能力失败的因果诊断](../entities/paper-cadet-capability-diagnosis.md)
- [预训练中的潜在分类与归纳](../entities/paper-latent-taxonomies.md)
- [严格等变注意力的表达取舍](../entities/paper-equivariant-attention-trade-offs.md)
- [用参考轨迹反馈修正智能体编排](../entities/paper-evosteer.md)
- [跨平台电脑操作裁判评测](../entities/paper-osreward.md)
- [电脑操作智能体的防御性安全评测](../entities/paper-dtap-agent-safety-evaluation.md)


- [可复现场景、自动换景与过程理解的真机机器人评测](../entities/paper-prototypebench.md)

- [ACORN](../entities/paper-acorn-targeted-review.md)：用生态结论的一致度评估主动复核，而不是用逐条分类准确率代替下游推断。

- [具身智能体评测](embodied-agent-benchmarking.md)
- [具身评测与基准导航](../overview/hub-embodied-eval-benchmark.md)
- [AI Agent 评测](../concepts/ai-agent-evaluation.md)

## 参考来源

- [Anthropic：Demystifying evals for AI agents 核读归档](../../sources/sites/method-ai-benchmark-evaluation-primary-20261126.md)
- [原页面关联资料](../../sources/blogs/anthropic_demystifying_evals_ai_agents_2026-01-09.md)

## 推荐继续阅读

- [Anthropic：Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)

## 训练指标与实际能力

- [Anthropic：如何衡量模型能力以调节前沿研发节奏](../entities/anthropic-measuring-capabilities-pacing-frontier.md)：区分预训练损失、后训练能力和专门的风险评估。

## 对齐评测与部署证据

- [OpenAI 如何衡量模型对齐](../entities/openai-how-we-measure-alignment.md)
- [GPT-6.2 ChatGPT 系统卡](../entities/openai-gpt-6-2-chatgpt-system-card.md)
- [智能体安全的评测与生产行为差距](../entities/paper-openai-eval-production-behavior-gap.md)
- [OpenAI 模型不对齐事件披露框架](../entities/openai-model-misalignment-reporting-framework.md)
- [用部署模拟在发布前评估模型安全行为](../entities/paper-openai-deployment-simulation.md)
