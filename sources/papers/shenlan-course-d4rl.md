# D4RL: Datasets for Deep Data-Driven Reinforcement Learning

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/2004.07219) · [arXiv 摘要](https://arxiv.org/abs/2004.07219)
- **核对范围：** arXiv v4 全文，正文 §§1–7、附录 A–G；核对任务与样本数、原始和归一分数、数据出处与切分。
- **通读：** 已完成
- **版本指纹：** SHA-256 `8a7b164dda59674366520aabbd6717b1049b489af383cb9b17b505b861799f5f`。
- **作者仓入口：** [D4RL 固定提交](https://github.com/Farama-Foundation/D4RL/tree/89141a689b0353b0dac3da5cba60da4b1b16254d)。已核其公开 HEAD 与 README；未核全量源码或权重，本轮不画运行调用时序。

## 核心摘录（归纳）

1. 方法：有不同任务、采集策略和次优程度；归一分数取决于环境定义的参考回报，不等于成功率。
2. 指标与条件：MuJoCo locomotion、AntMaze、Adroit 等不同任务族不能直接合并解释。
3. 使用边界：现代 Farama Minari 是数据格式与分发工具，不意味着旧 dataset IDs 或评分基准原样替换。

对 wiki 的映射：[D4RL：离线强化学习参考数据和基准](../../wiki/entities/paper-d4rl.md)。

## 全文复核

归一分数为 100 倍的相对随机／专家回报差，可能为负或超 100。训练不与环境交互，但原论文评估在仿真环境滚动。Kitchen mixed 无完整成功轨迹，partial 则含成功子集。
