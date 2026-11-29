# Anthropic｜Returning to the Neuron Basis for Interpretability, Part 2: Using Neurons For Safety Applications

- **标题：** Returning to the Neuron Basis for Interpretability, Part 2: Using Neurons For Safety Applications
- **作者：** Jasmine Shone、Lisa Dunlap
- **机构：** 安索罗匹克（Anthropic）
- **发表日期：** 2026-11-23
- **类型：** Anthropic Alignment Science Blog 官方技术研究长文，非会议或期刊论文
- **官方全文：** <https://alignment.anthropic.com/2026/neuron-basis-applications/>
- **配套全文：** <https://alignment.anthropic.com/2026/neuron-basis-theory/>
- **核对范围：** 官方技术长文，含神经元选择、零样本检测和检索、行为引导、微调审计、遗忘评估、结论和讨论、图 1–7 与附录 A–D；核对了模型、分母与对照，不声称完成实验复现。
- **通读：** 已完成
- **入库日期：** 2026-11-29

## 核对摘记

- **零标签并非零数据：** 候选使用模型权重、激活语料、类别描述或合成短语，检索验证还使用模型判读；AxBench 的激活检测与安全分类的残差探针不是同一个分数。→ [应用篇节点](../../wiki/entities/paper-anthropic-neuron-basis-applications.md)
- **分开看覆盖面和效果：** 500 个 AxBench 概念上 0.903 AUROC，在作者的比较中高于文本嵌入 0.875 和最佳 SAE 0.888，低于用标签训练的探针约 0.97；六模型安全分类在 11/16 个集合优于文本搜索。→ [应用篇节点](../../wiki/entities/paper-anthropic-neuron-basis-applications.md)
- **权重证据补充黑盒行为：** 68 个 LoRA 适配器包括 58 个带隐藏行为的样本和 10 个无害对照；报告正确率 40%、61%、75% 的分母是隐藏行为样本上的重复审计，并不是随机分发模型的安全保证。→ [应用篇节点](../../wiki/entities/paper-anthropic-neuron-basis-applications.md)
- **测量格式影响遗忘结论：** 23 个实验检查点中，14 个在另一种答案评分格式下，对基座答对的问题仍有过半给正确项最高分。这里保留审计结论，不复刻恢复流程或危险内容。→ [应用篇节点](../../wiki/entities/paper-anthropic-neuron-basis-applications.md)

## 开放状态

截至 2026-11-29，在两篇官方技术文及其附录未见这两项研究完整的可运行实现或复现实验命令。文中使用的开源权重、第三方数据和既有研究的 J-lens 文件是输入或外部依赖，不代表作者发布了整套实验代码。
