# Weird Generalization and Inductive Backdoors: New Ways to Corrupt LLMs

- **原文：** https://arxiv.org/html/2512.09742v1 ｜ https://arxiv.org/pdf/2512.09742v1
- **日期：** 2025-12-10，v1。
- **作者：** Jan Betley、Jorio Cocola、Dylan Feng、James Chua、Andy Arditi、Anna Sztyber-Betley、Owain Evans；Truthful AI、MATS Fellowship、Northeastern University、Warsaw University of Technology、UC Berkeley。
- **核对范围：** 70 页 PDF 已取得；已补核摘要、§1–8、附录 B–H 的主要结果和对照条件；未完整逐页核对全部原始样本、逐字提示及图像，不复制能直接训练异常行为的材料。论文链接的官方 GitHub 仓可读，README 声明提供实验材料、评估代码和部分 LoRA；仓库根目录未见 LICENSE，未下载权重、未运行或完整审计实现。项目页 https://weird-generalization.com/ 可以访问但检索未取得正文。
- **通读：** 未完成

- **官方仓：** https://github.com/JCocola/weird-generalization-and-inductive-backdoors （作者 README 与论文链接一致；仅核查项目级入口与公开状态，不传播具体样本或触发步骤）。

## 证据摘要

- 作者通过多种窄域后训练展示无关域行为也可能发生系统性变化。古语鸟名的学习可迁移成历史时代相关回答；数据概念关联和预训练知识是需要考虑的候选解释，不是训练数据中每条显式指令都被照搬。
- 文中报告某些有条件行为会扩展到训练样本未直接呈现的上下文。此处仅作为回归测试覆盖范围的证据，不复制训练样本、触发形式或构造步骤。
- 对同一基础评测的配对对照尤其重要。附录 H 的数学问答对照（表9）即便相关异常内容比例很低，任务正确率也可能随采样参数和条件变化：greedy 两组准确率90.75%与90.77%，异常内容比例0.00%与0.05%；较高采样温度下两组相应出现80.79%与77.98%的准确率，异常内容比例0与0.88%。这些只对应作者的特定模型与问题集。
- 稀疏自编码器（SAE）分析提示某些概念表征与跨域行为变化相关；作者讨论归纳先验的假说与证据限制，不等于证明了解释所有泛化的因果机制。
- 附录 B.3 报告特定 GPT-4.1 实验的63%历史时代相关回答，现代合成数据对照为0；B.6 指不同随机种子差异显著。B.7 DeepSeek V3.1 四个种子观察到类似效应，但 Qwen3 8B/32B 在同项实验未出现显著效应，另一城市名称试验则成功复现。不同模型和任务不应合并泛化。
- 工程映射：训练内容本身看似无害不足以保证跨域行为；用固定任务/可控上下文、独立判官和实际输出日志检验非目标变化及回归风险。

## Wiki

- [Weird Generalization](../../wiki/entities/paper-weird-generalization-inductive-backdoors.md)
- [微调副作用监测](../../wiki/methods/finetuning-side-effect-audit.md)
