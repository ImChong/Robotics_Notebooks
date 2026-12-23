# DexWLA: Scaling Embodied Foundation Models for Agentic Dexterous Manipulation

- **资料类型：** 技术报告 / arXiv 预印本
- **原文：** [arXiv 2612.35449v1](https://arxiv.org/abs/2612.35449v1) · [HTML](https://arxiv.org/html/2612.35449v1)
- **项目：** https://dexwla.github.io/
- **机构：** Sharpa Robotics、上海交通大学；项目负责人 Zhijie Deng（SJTU）
- **核对日期：** 2026-12-23（北京时间）
- **核对范围：** 下载 arXiv v1 全文 HTML（534054 bytes），通读正文 §1–6、图表文字、贡献者分工及附录 A–H（策略部署、训练推理基础设施、模型结构与动作索引、Kitchen10、真实实验、语音、纠偏、拼图）；项目站另归档。未执行训练、仿真或实机。
- **通读：** 已完成
- **代码：** 项目主页 Coming soon，未核实独立可执行实现、权重和完整数据。
- **对应节点：** [DexWLA](../../wiki/entities/paper-dexwla.md)

## 摘录与映射

- §2 区分 32k 小时原始 ego 规模与 32,127 小时含增广总预训练规模；目标 mask 在手、时间和通道独立实施。§3 预测分支训练后移除；SALA 潜动作和当前接触编码不是直接的电机指令。对应 wiki 核心机制。
- 附录 B–C：120 维统一动作、64 步 60Hz、133 个上下文 token；41ms 单 4090 测试明确排除记忆与接触编码器。表 5 的通道索引见 wiki。
- §5 与附录 D–H：仿真 Kitchen10 固定底座 595/1000；真机未专项微调 65/100；六接触任务微调 83/120；精密插入仍低。语音停止判断不等于实际制动；受扰拼图为仿真。对应评测表。
