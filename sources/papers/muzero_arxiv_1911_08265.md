# Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model

- **类型：** paper
- **作者：** Julian Schrittwieser、Ioannis Antonoglou、Thomas Hubert、Karen Simonyan、Laurent Sifre、Simon Schmitt、Arthur Guez、Edward Lockhart、Demis Hassabis、Thore Graepel、Timothy Lillicrap、David Silver
- **机构：** DeepMind
- **原文：** [arXiv v2](https://arxiv.org/abs/1911.08265v2) · [PDF](https://arxiv.org/pdf/1911.08265v2) · [Nature 2020 正式版](https://doi.org/10.1038/s41586-020-03051-4) · [作者团队解读](https://deepmind.google/blog/muzero-mastering-go-chess-shogi-and-atari-without-rules/)
- **核对范围：** arXiv v2 PDF 21 页，正文方法、棋类和 Atari 实验、预算消融与结论，附录包括 AlphaZero 对照、树搜索、训练和网络设置及逐任务结果。
- **官方补充工件：** [同版 arXiv 源包](https://arxiv.org/src/1911.08265v2) 内含 `anc/pseudocode.py` 和比赛及消融 JSON。伪代码的 `play_game`、`run_mcts`、`backpropagate` 经静态核对并通过 Python 编译检查；未运行网络、环境、训练或模型评测。
- **通读：** 已完成

## 核心证据

1. **训练与搜索（§3、图 1、附录 B–C）。** 表征编码根状态，动力学预测下一隐状态和奖励，预测头读出策略与价值。节点选择依赖先验、已有价值和访问统计，评价叶子后回传折扣奖励与价值；访问分布给策略训练作目标。→ 对 wiki 的映射：[MuZero 原论文详情](../../wiki/entities/paper-muzero-planning-latent-dynamics.md)。
2. **规则输入的边界（附录 A）。** 学到的转移替代树内规则模拟和终局判定，当前根仍可查询真实环境合法动作。训练仍与环境交互收集观测和奖励。→ 对 wiki 的映射：[基于模型的强化学习](../../wiki/methods/model-based-rl.md)。
3. **实验外推的边界（§4、图 2–3、表 S1）。** Atari 57 个游戏使用论文指定协议；相对 R2D2 在 42 个上得分较高，棋类与 AlphaZero 对照采用棋类搜索设置。没有机器人实验，也不提供连续动作、硬实时、接触安全保证。→ 对 wiki 的映射：[规划主导型世界模型](../../wiki/overview/embodied-wm-route-planning.md)。
