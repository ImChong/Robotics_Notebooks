---
type: entity
tags: [paper, manipulation, vla, microsoft]
status: complete
updated: 2026-10-06
arxiv: "2609.38164"
related:
  - ../tasks/manipulation.md
  - ../methods/vla.md
  - ../overview/frontier-manipulation-2026-09-28-10-02.md
sources:
  - ../../sources/blogs/frontier_manipulation_2026_09_28_10_02.md
summary: "Rho 是一组 5B 参数、开放权重的双臂 VLA。作者把“通用预训练 → embodiment midtraining → task adaptation”明确拆成几个阶段：先得到 Rho-base，再针对 YAM Box、UR AI Trainer、FR3 Duo 三种双 臂机器人进行本体级中间训练，最后使用少量任务数据适配。更有意思的是它的在线适应方式"
original:
  - ../../sources/papers/next500-20261212-rank-340.md
---

# Rho：面向高效适应的 VLA 基础模型

**Rho: A Foundation for Efficiently Adaptable VLA Models**（[arXiv:2609.38164](https://arxiv.org/abs/2609.38164)）聚焦一个机器人学习/控制缺口：通用 VLA 一方面需要从大规模数据获得跨任务能力，另一方面部署到具体机器人后又需 要低成本适应。现有方案通常需要针对目标本体重新进行大量 Fine-Tuning，机器人上线后遇到训练分布边 缘的新情况时，也很难通过少量人工纠正快速更新。文章列出的机构：Microsoft Research。

## 一句话定义

Rho：面向高效适应的 VLA 基础模型是一项针对「通用 VLA 一方面需要从大规模数据获得跨任务能力，另一方面部署到具体机器人后又需 要低成本适应。现有方案通常需要针对目标本体重新进行大量 Fine-Tuning，机器人」提出的研究；其贡献应理解为一条方法或评测线索，具体实现细节以论文原文为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉、语言与动作联合建模的策略接口 |
| RL | Reinforcement Learning | 通过环境回报优化控制策略 |
| OOD | Out-of-Distribution | 训练分布之外的测试条件 |

## 为什么重要

- **问题定位：** 通用 VLA 一方面需要从大规模数据获得跨任务能力，另一方面部署到具体机器人后又需 要低成本适应。现有方案通常需要针对目标本体重新进行大量 Fine-Tuning，机器人上线后遇到训练分布边 缘的新情况时，也很难通过少量人工纠正快速更新
- **方法侧重点：** Rho 是一组 5B 参数、开放权重的双臂 VLA。作者把“通用预训练 → embodiment midtraining → task adaptation”明确拆成几个阶段：先得到 Rho-base，再针对 YAM Box、UR AI Trainer、FR3 Duo 三种双 臂机器人进行本体级中间训练，最后使用少量任务数据适配。更有意思的是它的在线适应方式：不修改冻 结的 Flow-Matching Action Expert，而是训练一个轻量 latent policy，根据当前 observation 选择输入 Action Expert 的 noise。 只使用约 15 条人工纠正 episode，就可以把策略推向原离线 Fine-Tuning 分布之外 的任务状态。基础模型、三个本体 Checkpoint 和数据均已公开
- **阅读边界：** 这条工作适合与相关任务/算法并读；文章摘要不足以证明方法能直接迁移到另一机器人或应用场景。

## 方法栈与流程总览

```mermaid
flowchart LR
  P["问题：通用 VLA 一方面需要从大规模数据获得跨任务能力，另一方面部署到具体机器人后又需 要低成本适应。现有方案通常需要针对目标本体重新进行大量 Fine-Tuning，机器人上线后"] --> M["机制：Rho 是一组 5B 参数、开放权重的双臂 VLA。作者把“通用预训练 → embodiment midtraining → task adaptation”明确拆成几个阶段："] --> E["结果：原文评测需核验"]
```

此图只归纳文章摘要中明确给出的「问题—方法」关系，不替代论文方法图或实际运行时序。

## 方法

文章归纳的关键机制是：Rho 是一组 5B 参数、开放权重的双臂 VLA。作者把“通用预训练 → embodiment midtraining → task adaptation”明确拆成几个阶段：先得到 Rho-base，再针对 YAM Box、UR AI Trainer、FR3 Duo 三种双 臂机器人进行本体级中间训练，最后使用少量任务数据适配。更有意思的是它的在线适应方式：不修改冻 结的 Flow-Matching Action Expert，而是训练一个轻量 latent policy，根据当前 observation 选择输入 Action Expert 的 noise。 只使用约 15 条人工纠正 episode，就可以把策略推向原离线 Fine-Tuning 分布之外 的任务状态。基础模型、三个本体 Checkpoint 和数据均已公开

**输入与输出。** 文章所述输入包括任务相关的视觉、本体状态、动作示范或控制指令，取决于原文具体设定；输出是论文提出的策略、表示、评测协议或控制机制。由于附件未给出完整实验协议，实际 observation/action 定义与控制频率应从论文方法节核查。

## 实验与评测

- **附件提供的证据：** Rho 是一组 5B 参数、开放权重的双臂 VLA。作者把“通用预训练 → embodiment midtraining → task adaptation”明确拆成几个阶段：先得到 Rho-base，再针对 YAM Box、UR AI Trainer、FR3 Duo 三种双 臂机器人进行本体级中间训练，最后使用少量任务数据适配。更有意思的是它的在线适应方式：不修改冻 结的 Flow-Matching Action Expert，而是训练一个轻量 latent policy，根据当前 observation 选择输入 Action Expert 的 noise。 只使用约 15 条人工纠正 episode，就可以把策略推向原离线 Fine-Tuning 分布之外 的任务状态。基础模型、三个本体 Checkpoint 和数据均已公开
- **复核要点：** 先确认论文中的机器人/仿真器、训练数据与 baseline，再将成功率或误差等数字按相同任务协议比较。
- **定量结果：** 若附件段落未明确报告数值，不在此补造；点击 arXiv 原文查看完整表格与消融。

## 源码运行时序图

**源码运行时序图不适用。** 本次综述 PDF 未附该论文的官方项目页或代码仓库链接，当前无法核验可运行训练/推理入口；这不等于判定其未开源。

## 工程实践

| 环节 | 复现时需要核对 |
|------|----------------|
| 观测与动作 | 传感器、状态维度、动作表示及控制频率是否与目标机器人一致 |
| 训练/推理 | 是否需要仿真、预训练模型、额外传感器或在线优化器 |
| 评测 | 场景划分、baseline、失败定义与真实机器人验证条件 |
| 源码/项目资源 | 综述未附官方项目页或运行仓库，开源状态未核验。 |

## 结论

**一句话总判：** Rho 是一组 5B 参数、开放权重的双臂 VLA。作者把“通用预训练 → embodiment midtraining → task adaptation”明确拆成几个阶段：先得到 Rho-base，再针对 YAM Box、UR AI Trainer、FR3 Duo 三种双 臂机器人进行本体级中间训练，最后使用少量任务数据适配。更有意思的是它的在线适应方式：不修改冻 结的 Flow-Matching Action Expert，而是训练一个轻量 latent policy，根据当前 observation 选择输入 Action Expert 的 noise。 只使用约 15 条人工纠正 episode，就可以把策略推向原离线 Fine-Tuning 分布之外 的任务状态。基础模型、三个本体 Checkpoint 和数据均已公开从文章摘要能确认研究动机与方法主线，但性能与可复现边界需要以原文核实。

1. **先核对问题设定。** 确认其观测、机器人本体与动作接口是否匹配目标应用。
2. **把方法拆成可验证模块。** 逐一查明表示、策略、控制器或数据处理的作用，避免只按论文命名判断。
3. **复现优先看消融与失败条件。** 检查增益来自关键模块还是数据规模、额外传感器或更宽松的评测设置。
4. **不要把文章摘要当成开源状态证明。** 当前详情只记录文章所载信息；代码与数据状态未在本次资料中核验。

## 局限与风险

- 当前总结来自两篇综述 PDF，未对每篇原文逐项复核；实验数字、模型版本和技术细节应以 arXiv 页面/正文为准。
- 综述没有提供本条论文的项目页或代码仓库链接，因此不推断「已开源」或「未开源」，也不绘制源码运行时序图。
- 若方法依赖专用传感器、动作先验、预训练 checkpoint 或定制低层控制器，迁移成本需单独评估。

## 与其他工作对比

| 维度 | 本工作 | 阅读时对照 |
|------|---------|-------------|
| 研究缺口 | 通用 VLA 一方面需要从大规模数据获得跨任务能力，另一方面部署到具体机器人后又需 要低成本适应。现有方案通常需要针对目标本体重新进行大量 Fine-Tuning，机器人上线后遇到训练分布边 缘的新情 | 相关任务页中常用方法的输入与输出 |
| 方法主线 | Rho 是一组 5B 参数、开放权重的双臂 VLA。作者把“通用预训练 → embodiment midtraining → task adaptation”明确拆成几个阶段：先得到 Rho-base | 直接策略、模型/规划或学习式控制基线 |
| 证据边界 | 综述提要；以原文评测表和消融为准 | 相同机器人、相同场景、相同成功标准 |

## 关联页面

- [【9.28–10.2 前沿论文动态】Manipulation](../overview/frontier-manipulation-2026-09-28-10-02.md)
- [Manipulation](../tasks/manipulation.md)
- [Vision-Language-Action](../methods/vla.md)

## 参考来源

- [【9.28–10.2 前沿论文动态】Manipulation 综述条目](../../sources/blogs/frontier_manipulation_2026_09_28_10_02.md)
- [arXiv:2609.38164](https://arxiv.org/abs/2609.38164)

## 推荐继续阅读

- [arXiv 原文](https://arxiv.org/abs/2609.38164)
- [Manipulation任务页](../tasks/manipulation.md)


## 一手证据核对：表 1–5 与动作专家适配

表 4 的动作专家形状扫描来自 40k 适配步的 RoboEval，表 5 固定宽度与头维度再做压缩；不能把全部收益只归因于总参数。

比较训练预算与计算精度的同时须单独测端到端时延；模型骨干尺寸不是部署指标。

- [原文核对归档](../../sources/papers/next500-20261212-rank-340.md)。
