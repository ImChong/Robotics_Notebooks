# Weird Generalization and Inductive Backdoors: New Ways to Corrupt LLMs

- **原文：** https://arxiv.org/html/2512.09742v1 ｜ https://arxiv.org/pdf/2512.09742v1
- **日期：** 2025-12-10，v1。
- **作者：** Jan Betley、Jorio Cocola、Dylan Feng、James Chua、Andy Arditi、Anna Sztyber-Betley、Owain Evans；Truthful AI、MATS Fellowship、Northeastern University、Warsaw University of Technology、UC Berkeley。
- **核对范围：** 70 页 PDF 已取得；核对摘要、§1、§3–8 主要实验与讨论以及附录目录、B、D、H 的部分定量结果。未逐页阅读完整附录及逐字实例/触发样本；不复制能直接训练异常行为的材料。论文提到开放权重 LoRA，但本次未下载或核验其许可证及源码。
- **通读：** 未完成

## 证据摘要

- 作者通过多种窄域后训练展示无关域行为也可能发生系统性变化。古语鸟名的学习可迁移成历史时代相关回答；数据概念关联和预训练知识是需要考虑的候选解释，不是训练数据中每条显式指令都被照搬。
- 文中报告某些有条件行为会扩展到训练样本未直接呈现的上下文。此处仅作为回归测试覆盖范围的证据，不复制训练样本、触发形式或构造步骤。
- 对同一基础评测的配对对照尤其重要。附录 H 的数学问答对照（表9）即便相关异常内容比例很低，任务正确率也可能随采样参数和条件变化：greedy 两组准确率90.75%与90.77%，异常内容比例0.00%与0.05%；较高采样温度下两组相应出现80.79%与77.98%的准确率，异常内容比例0与0.88%。这些只对应作者的特定模型与问题集。
- 稀疏自编码器（SAE）分析提示某些概念表征与跨域行为变化相关；作者讨论归纳先验的假说与证据限制，不等于证明了解释所有泛化的因果机制。
- 工程映射：训练内容本身看似无害不足以保证跨域行为；用固定任务/可控上下文、独立判官和实际输出日志检验非目标变化及回归风险。

## Wiki

- [Weird Generalization](../../wiki/entities/paper-weird-generalization-inductive-backdoors.md)
- [微调副作用监测](../../wiki/methods/finetuning-side-effect-audit.md)
