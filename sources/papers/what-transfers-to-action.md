# What Transfers to Action: Linking VLM Capabilities to VLA Performance

- **类型：** paper
- **作者：** Pengyu Yan、Yichen Zhu、Kaixuan Wang、Zecong Tang 等
- **机构：** 浙江大学、香港大学、华中科技大学、中国科学院自动化研究所
- **原文：** [arXiv:2612.05699v1](https://arxiv.org/abs/2612.05699v1) · [HTML](https://arxiv.org/html/2612.05699v1) · [PDF](https://arxiv.org/pdf/2612.05699v1)
- **发布日期：** 2026-12-03（v1）
- **核对范围：** v1 正文第 1–5 节、附录第 6–9 节，含输入口径、干预结果、逐任务成功率和问答审计；核对作者公开资源的模型文件索引，未运行数据或模型。
- **通读：** 已完成
- **官方资源：** [Hugging Face](https://huggingface.co/VLM-VLA/VLM-VLA/tree/a85786a0b6cb13f9060a785329de4bcb2eb15393) 快照含两份 benchmark tar 与 MV/MVS 各五个策略检查点；本次未核实独立训练与干预源码。
- **沉淀到：** [What Transfers to Action](../../wiki/entities/paper-what-transfers-to-action.md)

论文先评估 12 个 VLM 的操作相关问答，再用统一 StarVLA PI-v3 配置适配五个骨干，分析 VQA 分数与仿真闭环表现的关系。第 4.3 节、表 3 显示，输入匹配时 Pearson 相关在 MV 设置为 0.845，在 MVS 设置为 0.694；样本是五个骨干。第 4.4 节、表 4 的反事实替换仅分析符合条件的场景对；动作向供体条件移动不等于直接提升闭环成功率。
