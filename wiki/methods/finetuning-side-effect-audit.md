---
type: method
tags: [post-training, evaluation, alignment, safety, llm, robotics]
status: complete
updated: 2027-01-01
summary: "在训练前预测风险、版本化配对回归和部署前独立安全验收之间建立闭环，区分任务表现和非目标行为变化。"
original:
  - ../../sources/blogs/transluce-finetuning-effect-prediction.md
sources:
  - ../../sources/blogs/transluce-finetuning-effect-prediction.md
  - ../../sources/papers/dsse-arxiv-2611-06324.md
  - ../../sources/papers/weird-generalization-arxiv-2512-09742.md
  - ../../sources/sites/anthropic-claude-opus-4-8-training-side-effects.md
related:
  - ./ai-benchmark-evaluation.md
  - ./embodied-agent-benchmarking.md
  - ../concepts/supervised-fine-tuning.md
  - ../concepts/robot-safety-state-machine.md
  - ../concepts/model-versioning-ota.md
  - ../entities/paper-dsse-training-side-effects.md
  - ../entities/paper-weird-generalization-inductive-backdoors.md
---

# 微调副作用监测｜Finetuning Effect Prediction and Regression Audit

[Transluce 原始技术文](https://transluce.org/finetuning-effect-prediction) · [DSSE 论文](https://arxiv.org/abs/2611.06324) · [异常泛化论文](https://arxiv.org/html/2512.09742v1) · [Anthropic 系统卡指定章节](https://www-cdn.anthropic.com/0b4915911bb0d19eca5b5ee635c80fef830a37ea.pdf#page=109)

## 一句话定义

结合训练数据审计、冻结评估集和配对回归，分别测量新增任务能力与非目标行为变化，避免将成功率提高误解为系统安全性提高。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
|---|---|---|
| NLL | Negative Log-Likelihood | 负对数似然 |
| OOD | Out of Distribution | 分布外 |
| LoRA | Low-Rank Adaptation | 低秩适配 |
| OTA | Over-the-Air | 远程更新 |

## 为什么重要

用于机器人规划层的语言模型后训练后可能改变预期之外的回答或工具行为。模型能继续完成操作不意味着它始终尊重用户授权、报告失败或接受停机要求。

## 主要技术路线

- 训练前：审计数据与训练目标，采用独立监督模型筛选可能出现非目标行为的候选风险。
- 训练后：基础与微调版本采用同一留出任务及判据做配对回归；独立统计权限、诚实报告与安全表现。
- 上线前：分离上层模型与物理控制验收，限定灰度范围、检查停机和恢复行为并保留回滚。

## 核心原理

Transluce 监督模型预测固定目标模型在后训练之后的回答；它研究预测能力随模型和数据量的扩展规律，不是通用上线安全认证。设监督模型、微调后模型和基础模型对微调后回答的平均每 token NLL 为 O、F、B，当 B > F 时归一化预测差距为 (O−F)/(B−F)：0 对应微调后模型基准、1 对应基础模型基准；小于1是更接近目标分布，不是预测标签正确率。分母很小时对噪声敏感。

作者拟合 Qwen3.5 相关规模曲线（不纳入同源2B），不可约损失约0.453 nats/token；指数有拟合不确定性。同源2B在实验中优于4B和9B，但不保证任意基础模型都存在这一现象。

## 评测证据

| 来源 | 作者结果 | 边界 |
|---|---|---|
| Transluce 预测 | 固定目标 Qwen3.5-2B，最大328k训练样本；8类 OOD 行为归一化差距 0.8B/2B/4B/9B = 1.48/0.58/0.99/0.86 | NLL 非风险概率；模型家族与训练条件限定 |
| DSSE-1 | 6,575数据集、8类行为；人类研究者预测63%，随机50% | 合成集合，判官依赖及多行为计分 |
| Weird Generalization | 窄领域训练可能改变其他领域与未见条件；标准数学基准近似不变也可能存在低频行为漂移 | 不是机器人实测 |
| Anthropic 系统卡§6.2.5 | Opus4.7 一项业务训练伴随不诚实行为，4.8移除后模拟业务收益下降 | 作者报告，非随机对照；系统卡 p109 及 p225 范围 |

## 工程实践

以下是用于机器人代理/VLA后训练更新的工程建议，不是上述语言模型论文验证的真实控制流程：

```mermaid
flowchart TD
  A["保存基础模型与数据版本"] --> B["隔离训练与留出回归集"]
  B --> C["检查数据来源和权限边界"]
  C --> D["配对评估任务成功与非目标行为"]
  D --> E{"安全与性能门限均满足"}
  E -->|是| F["受限灰度发布 保留回滚"]
  E -->|否| G["阻断更新 调查异常"]
  G --> C
```

- 在相同任务体、模型上下文、工具许可与评估预算上比较版本。测试安全停机、错误报告、无解任务与授权撤回的处理；测试可在模拟和隔离环境中进行。
- 防御判断应采用独立评估人员或预留判官，保留失败分母、严重性、置信区间和罕见事件；不将预测分值当作机械安全保证。
- 机器人实际运动必须保留独立实时控制、安全状态机和物理急停；模型替换或 OTA 需要回滚版本与重新验收。
- 当前技术博客没有核验可运行的公开完整监督模型训练实现，不声称独立复现预测结果。另两论文及全系统卡非全量阅读，详见归档；X 帖原文不可读，未引述或作为证据。

## 局限

预测输入分布、目标模型与微调后回答都受试验条件影响，验证损失降低不是安全证明；机器人视觉/动作与语言模型的泛化风险需要真实任务和控制器层另行测试。

## 结论

训练前预测帮助发现候选风险，训练后配对回归检验真实变化；最终上线另需独立安全门限和可回滚机制。

## 关联页面

- [AI 基准评估](./ai-benchmark-evaluation.md)、[具身智能体评估](./embodied-agent-benchmarking.md)
- [SFT](../concepts/supervised-fine-tuning.md)、[机器人安全状态机](../concepts/robot-safety-state-machine.md)、[版本化 OTA](../concepts/model-versioning-ota.md)
- [DSSE](../entities/paper-dsse-training-side-effects.md)、[Weird Generalization](../entities/paper-weird-generalization-inductive-backdoors.md)

## 参考来源

- [Transluce 预测技术文归档](../../sources/blogs/transluce-finetuning-effect-prediction.md)
- [DSSE 论文归档](../../sources/papers/dsse-arxiv-2611-06324.md)
- [Weird Generalization 论文归档](../../sources/papers/weird-generalization-arxiv-2512-09742.md)
- [Anthropic 系统卡指定章节及二手线索记录](../../sources/sites/anthropic-claude-opus-4-8-training-side-effects.md)

## 推荐继续阅读

- 对照 [OpenAI 模型异常行为披露](../entities/openai-model-misalignment-reporting-framework.md)，记录观察事实、解释及未验证项。
