# Exploring Visual Representations for World-Action Models

- **类型：** paper
- **作者或维护者：** Jiacheng Dong、Lin-Zhuo Chen 等
- **机构：** 香港科技大学、南京大学、诺丁汉大学、蚂蚁集团 Robbyant
- **核对范围：** arXiv v2 正文 §§1–7，附录 A–F（数据、耦合式、消融、运行条件与真实任务），核查公式 1–3。
- **通读：** 已完成
- **原文：** [摘要](https://arxiv.org/abs/2612.12528v2) · [PDF](https://arxiv.org/pdf/2612.12528v2) · [HTML](https://arxiv.org/html/2612.12528v2)
- **项目页：** https://robbyant-research.github.io/VR4WAM/
- **官方仓：** https://github.com/robbyant-research/VR4WAM/tree/625d85a201b8a603d51af03665b9c87a7da26ad0
- **附属资源：** [公开权重](https://huggingface.co/Robbyant-Research/VR4WAM)

## 核心摘录

1. 研究将两种重建隐空间与四种预训练编码器表征置于同一骨干下，从头训练超过 100 个模型。Feature Forcing 预测第二种表征并将预测结果反馈给世界分支；不是把两个冻结编码输出简单拼成输入。 对 wiki 的映射：[核心原理](../../wiki/entities/paper-vr4wam.md#核心原理)。
2. 约 24,000 小时双臂数据的预训练版本，在 RoboTwin、RoboCasa 取得作者报告的领先成绩；RoboDojo 的领先限定为无记忆策略。要把分布内拟合和分布外泛化分开比较。 Feature Forcing 有额外计算开销；作者报告的真机结果建立在任务专用后训练上。 对 wiki 的映射：[评测与证据](../../wiki/entities/paper-vr4wam.md#评测与证据)。
3. 特定骨干、预训练编码器与评测分布的结论，不代表所有 WAM 或真机条件；已有权重不等于能从原始数据复训。FR3 管插入经过 46 条指定任务示范后训练；耦合版在分布内为 15/20、未见初始位置为 9/20。 对 wiki 的映射：[局限与风险](../../wiki/entities/paper-vr4wam.md#局限与风险)。
