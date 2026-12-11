# Lend Me Your Hands: Exploring Egocentric-Only Pretraining of World Action Models

- **类型：** paper
- **作者或维护者：** Kaiwen Song、Tenghui Wang、Kerui Ren、Yuping He 等
- **机构：** 上海人工智能实验室、中国科学技术大学、上海交通大学、浙江大学等
- **核对范围：** arXiv v1 正文 §§1–6 与附录 A–H（ACONe、架构、数据、重建、完整消融、遮挡和讨论），核查公式 3。
- **通读：** 已完成
- **原文：** [摘要](https://arxiv.org/abs/2612.15069v1) · [PDF](https://arxiv.org/pdf/2612.15069v1) · [HTML](https://arxiv.org/html/2612.15069v1)
- **项目页：** https://kevin2000a.github.io/lend_me_your_hands/
- **官方仓：** https://github.com/kevin2000A/LendMeYourHands/tree/50d32a82f4383ba077eeb6bdff31a84ffd605480
- **附属资源：** [权重集合](https://huggingface.co/collections/kevin0002/lend-me-your-hands) · [公开注释](https://huggingface.co/datasets/kevin0002/LendMeYourHands-data)

## 核心摘录

1. 将人手和机器人的动作映射到统一 80 维布局；空输入槽补零，空输出槽不计入损失。在保持后训练流程固定时逐项改变动作参考系、关节监督和视频输入。人类数据只用于预训练，策略仍用机器人示范适配。 对 wiki 的映射：[核心原理](../../wiki/entities/paper-lend-me-your-hands.md#核心原理)。
2. MIT 训练代码和预训练/下游权重公开；数据仓只公开 OpenAoE 与 Gen-HumanEgo 两源的处理后注释，不打包原始视频。其余来源的处理后注释不可假定已发布。 对 wiki 的映射：[评测与证据](../../wiki/entities/paper-lend-me-your-hands.md#评测与证据)。
3. 结论不是按小时成本等价，更不说明纯人类视频足以直接控制机器人；两个仿真评测的结果不代表真机通用性。 对 wiki 的映射：[局限与风险](../../wiki/entities/paper-lend-me-your-hands.md#局限与风险)。
