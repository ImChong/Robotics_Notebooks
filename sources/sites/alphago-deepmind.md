# AlphaGo 官方研究资料（Google DeepMind）

- **核对范围：** 已核查并读取官方/一手页面全文（https://deepmind.google/blog/innovations-of-alphago/，HTTP 200 可读文本 14328 字符）。
- **通读：** 已完成

> 一手项目来源归档（复核日期：2026-10-10）

- **DeepMind 研究博客：** <https://deepmind.google/blog/innovations-of-alphago/>
- **Nature 论文：** [Mastering the game of Go with deep neural networks and tree search](https://doi.org/10.1038/nature16961)
- **Google Research 条目：** <https://research.google/pubs/mastering-the-game-of-go-with-deep-neural-networks-and-tree-search/>
- **正式比赛棋谱：** Nature 论文补充材料提供 AlphaGo 对 Fan Hui 的五盘棋谱。
- **官方代码状态：** 未找到公开的 AlphaGo 训练/推理代码或权重。公开论文、补充材料与比赛棋谱是可核验资料；社区复现需标注为独立实现。
- **实体页：** [AlphaGo](../../wiki/entities/paper-alphago.md)

## 阅读建议

先读 Nature 正文中的策略网络、价值网络和 MCTS 章节，再用补充棋谱观察搜索策略如何在实战中体现；不要把后续 AlphaGo Zero 的纯自博弈训练设定倒套到 2016 AlphaGo。
