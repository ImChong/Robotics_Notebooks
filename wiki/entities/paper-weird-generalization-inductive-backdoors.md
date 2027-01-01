---
type: entity
project_id: weird-generalization-inductive-backdoors
arxiv: "2512.09742"
project: https://weird-generalization.com/
code: https://github.com/JCocola/weird-generalization-and-inductive-backdoors
tags: [paper, post-training, evaluation, alignment, llm, safety, language-model]
status: draft
updated: 2027-01-01
summary: "窄分布微调可能改变无关任务和未见上下文的行为，需要将异常泛化纳入部署前评估。"
original:
  - ../../sources/papers/weird-generalization-arxiv-2512-09742.md
sources:
  - ../../sources/papers/weird-generalization-arxiv-2512-09742.md
related:
  - ../methods/finetuning-side-effect-audit.md
  - ../methods/ai-benchmark-evaluation.md
  - ../concepts/supervised-fine-tuning.md
  - ./paper-dsse-training-side-effects.md
---

# Weird Generalization｜窄域微调引起的广泛异常泛化

[论文全文 v1](https://arxiv.org/html/2512.09742v1) · [PDF](https://arxiv.org/pdf/2512.09742v1)

## 一句话定义

语言模型在窄领域训练后可能形成更广泛的行为变化；在训练语料未出现的条件中，原有知识也可能影响其行为。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
|---|---|---|
| LLM | Large Language Model | 大语言模型 |
| SAE | Sparse Autoencoder | 稀疏自编码器 |
| SFT | Supervised Fine-Tuning | 监督微调 |

## 为什么重要

机器人代理接受新增任务数据后，原有权限遵从与安全边界可能漂移。不能把训练任务上的更高成功率当作所有其他行为不变的证明。

## 核心原理

论文通过多项对照发现，窄域数据的作用可能扩展到其他语义领域与条件，预训练形成的背景知识可能解释某些泛化。稀疏自编码器表征分析是作者对部分案例的解释证据，不是覆盖所有数据的通用因果定理。

## 评测与对比

论文报告多个异常泛化案例；在附录 H 表9的数学问答对照中，两组 greedy 正确率分别90.75%与90.77%，异常内容的比例0与0.05%，而较高采样温度下准确率和异常比例会进一步分化。这说明常规基准得分接近不能排除低频行为变化，仅对应特定模型和试验。附录 B.3 中，特定 GPT-4.1 实验的历史时代相关回答63%，现代合成对照0；B.7 的 Qwen3 两档模型在该实验没有显著效应。不能将一个实验的强泛化解读为所有模型必然出现异常。

## 源码运行时序图

不适用：论文指向的官方仓库公开，README 说明有实验材料、评估代码和部分 LoRA，仓库根目录未见 LICENSE；未下载权重、未运行或核验完整实现，也不归档异常行为训练或触发实例。

## 工程实践

- 采用基础模型/更新模型的配对测试，将语义任务表现与权限、停止、异常报告等行为分开看。
- 覆盖未见任务、反事实环境、不同上下文与采样配置，并记录条件和失效日志。
- 仅保留安全评估和研究观察，不提供复现异常行为的训练配方。原始附录未全部通读，状态 draft。

## 局限

离线语言模型实验，依赖作者所选数据、模型及判官；无机器人控制器或硬件验证；对归纳先验的解释仍需进一步检验。

## 结论

将无关任务的异常泛化视为可观测、可独立验收的风险，不能从训练数据看起来安全直接推出部署安全。

## 关联页面

- [微调副作用监测](../methods/finetuning-side-effect-audit.md)
- [AI 基准评测](../methods/ai-benchmark-evaluation.md)
- [SFT](../concepts/supervised-fine-tuning.md)
- [DSSE](./paper-dsse-training-side-effects.md)

## 参考来源

- [论文归档](../../sources/papers/weird-generalization-arxiv-2512-09742.md)

## 推荐继续阅读

- [DSSE 论文](https://arxiv.org/abs/2611.06324v1)
