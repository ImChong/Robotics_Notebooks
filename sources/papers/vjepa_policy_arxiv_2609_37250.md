# V-JEPA Policy（预测视觉潜变量世界动作模型）

- **类型：** 论文
- **论文：** [arXiv:2609.37250](https://arxiv.org/abs/2609.37250)
- **版本：** v2 · 2026-10-10
- **机构：** 清华大学、上海交通大学、复旦大学、中国科学技术大学、圣路易斯华盛顿大学、中国电信人工智能研究院（TeleAI）、伽马智能（Gamma Robotics）
- **作者：** Yang Zhang、Jiangyuan Zhao、Chenyou Fan、Jiayu Hu、Xiu Yuan、Chenjia Bai、Xiu Li
- **项目页：** <https://breez3young.github.io/vjepa-policy/>
- **代码：** <https://github.com/breez3young/VJEPA-Policy>
- **核对日期：** 2026-12-25
- **核对范围：** arXiv v2 PDF 19 页，§1–6、图1–5、表1–11、附录 A–H；官方项目页、release 分支 README、核心 VJEPAPolicy.forward、LIBERO serve_policy/run_libero_client。
- **通读：** 已完成

## 核心摘录（释义）

1. 默认 V-JEPA 2.1 ViT-L 和 T5-XXL 冻结；每相机两帧作为 context tubelet，训练期完整 clip 产生未来监督；推理期未来 query 仅由已观测 context、指令、本体状态和学习到的位置提示预测。24 层 1024 宽 future predictor 与 24 层 512 宽 action expert 采用共享注意力接口，future/context 双向交换，动作专家读取 predictor 的 context K/V 并迭代生成 action chunk。损失为 latent L1 与 flow matching 速度 MSE；0.9B policy 参数中 0.6B 可训练，不能把冻结语言编码器和外部数据处理都等同为 0.9B 内存。
2. 实验与具体条件：见独立实体的实验表。
3. 预训练提高同等下游预算，但总计算不相等；真机分任务训练、各 baseline fine-tuning 预算不同，不是严格样本效率对比或零样本真机通用策略。模型卡列 LIBERO/GR1 和 DROID predictor checkpoint 均待发布；不能直接拉取作者策略跑推理。4090 核心延迟不等于机器人控制频率。

## 对 wiki 的映射

- [独立知识实体](../../wiki/entities/paper-vjepa-policy.md)
- [官方仓核查](../repos/vjepa-policy.md)
- [项目页核查](../sites/vjepa-policy.md)
