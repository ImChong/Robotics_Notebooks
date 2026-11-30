# DIAMOND: Diffusion for World Modeling — Visual Details Matter in Atari

- **一手原文：** [arXiv v2](https://arxiv.org/abs/2405.12399v2) · [HTML](https://arxiv.org/html/2405.12399v2) · [PDF](https://arxiv.org/pdf/2405.12399v2) · [作者项目页](https://diamond-wm.github.io/)
- **作者：** Eloi Alonso、Adam Jelley、Vincent Micheli、Anssi Kanervisto、Amos Storkey、Tim Pearce、François Fleuret。
- **机构：** 日内瓦大学、爱丁堡大学、微软研究院。
- **发表：** NeurIPS 2024 Spotlight；arXiv v2 发布于 2024-10-30。
- **核对范围：** arXiv v2 正文 §1–9、图表及附录 A–M；把主 Atari 100k 结果、§6 录用后追加的 CS:GO 静态演示、附录 M 的短程固定动作评测分别记录。用作者仓库和配置核对采样条件、rollout 与评测入口。
- **通读：** 已完成
- **实现与许可：** [Atari 源码（MIT）](https://github.com/eloialonso/diamond/tree/5bcd1599755b4f2fae8e5e079e02f0728e174965) · [CS:GO 分支](https://github.com/eloialonso/diamond/tree/851cefb497733d27f1b85c804104638765860fca) · [官方权重](https://huggingface.co/eloialonso/diamond)。代码 MIT 不覆盖第三方游戏 ROM、原始数据或权重的使用条款；未下载 ROM、执行训练或重评测。

关键定位：§3、附录 C–G 为 EDM、奖励终止模型和 imagined actor-critic；表 1、附录 H–J 为 Atari 得分与计时；§5 和附录 K–L 为自回归漂移及去噪步数；§6 和附录 M 是不同的视觉建模实验，不提供真机闭环结果。

- [知识库详情](../../wiki/entities/paper-sa-2405-12399-diamond-diffusion-for-world-modeling-visual-deta.md)
