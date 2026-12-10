# AlphaZero 官方研究资料（Google DeepMind）

- **核对范围：** 已核查并读取官方/一手页面全文（https://deepmind.google/blog/alphazero-shedding-new-light-on-chess-shogi-and-go/，HTTP 200 可读文本 16012 字符）。
- **通读：** 已完成

> 一手项目来源归档（复核日期：2026-10-10）

- **DeepMind 官方解读：** <https://deepmind.google/blog/alphazero-shedding-new-light-on-chess-shogi-and-go/>
- **Science 论文：** [A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play](https://doi.org/10.1126/science.aar6404)
- **开放预印本：** [arXiv:1712.01815](https://arxiv.org/abs/1712.01815)
- **棋谱资料：** DeepMind 官方页面提供部分国际象棋与将棋对局记录。
- **官方代码状态：** 未找到官方 AlphaZero 训练/推理实现或权重。第三方开源引擎即使复现论文思想，也不等于原始 DeepMind 实现。
- **实体页：** [AlphaZero](../../wiki/entities/paper-alphazero.md)

## 阅读边界

AlphaZero 的“通用”指同一搜索与自我对弈框架适配多种棋类，而不是任意任务的通用智能体；结果只与论文指定的基线版本、硬件和比赛协议对应。
