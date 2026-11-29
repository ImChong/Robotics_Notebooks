# Anthropic｜Returning to the Neuron Basis for Interpretability, Part 1: Answering Three Objections

- **标题：** Returning to the Neuron Basis for Interpretability, Part 1: Answering Three Objections
- **作者：** Jasmine Shone、Lisa Dunlap
- **机构：** 安索罗匹克（Anthropic）
- **发表日期：** 2026-11-23
- **类型：** Anthropic Alignment Science Blog 官方技术研究长文，非会议或期刊论文
- **官方全文：** <https://alignment.anthropic.com/2026/neuron-basis-theory/>
- **配套全文：** <https://alignment.anthropic.com/2026/neuron-basis-applications/>
- **核对范围：** 官方技术长文，含引言、J-lens/J-share 普查、三项发现、结论和讨论、图 1–5、表 1 与附录 A–D；核对了筛选后的跨层对照和 18 项事实追踪的分母；无独立全量复现。
- **通读：** 已完成
- **入库日期：** 2026-11-29

## 核对摘记

- **分清输入与输出：** SwiGLU 的 gate/up 决定依赖上下文的激活标量；down projection 的一列决定残差中写入的方向。激活正负分别分析，不把方向读出当因果证明。→ [理论篇节点](../../wiki/entities/paper-anthropic-neuron-basis-theory.md)
- **同符号多义罕见但存在：** 在四款模型的中层随机样本、对下一 token 概率有可测影响的带符号方向中，估计第三类约 1% 或更少；定向筛查累计找到 35 个实例。→ [理论篇节点](../../wiki/entities/paper-anthropic-neuron-basis-theory.md)
- **两个不同的跨层证据：** 选定概念的同范数随机方向注入对照，与同一概念在不同层贡献不同侧面的实验，分别回答“方向是否可迁移”和“原生层是否写同一信号”。→ [理论篇节点](../../wiki/entities/paper-anthropic-neuron-basis-theory.md)
- **事实是多路径，不是单元字典：** 在 Llama-3.1-8B-Instruct 的 18 项事实中，仅去掉直达答案的神经元，15 项仍以正确答案为首选。干预记录是局部因果证据，不是知识擦除或最小充分电路。→ [理论篇节点](../../wiki/entities/paper-anthropic-neuron-basis-theory.md)

## 开放状态

截至 2026-11-29，在两篇官方技术文及其附录未见这两项研究完整的可运行实现或复现实验命令。文中使用的开源权重、第三方数据和既有研究的 J-lens 文件是输入或外部依赖，不代表作者发布了整套实验代码。
