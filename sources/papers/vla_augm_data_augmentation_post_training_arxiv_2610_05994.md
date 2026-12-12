# VLA 后训练数据增强（arXiv:2610.05994）

- **原文版本：** [arXiv:2610.05994v1 PDF](https://arxiv.org/pdf/2610.05994v1)
- **核对范围：** 16 页原文；重点 §2–6、表 1–3 及附录 A 的 RLinf 超参与评测。
- **通读：** 已完成

**复核要点：** 仅训练时增强 critic 输入、让 actor 在采样和更新保留干净图像，相对无增强的 LIBERO-Plus 增益分别为 π0.5 +7.8、GR00T N1.5 +10.0 个百分点。

> 来源归档（paper）

- **标题：** How (and How Not) to Use Data Augmentation in VLA Post-Training
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.05994>
- **PDF：** <https://arxiv.org/pdf/2610.05994>
- **项目页：** <https://bramgrooten.nl/vla-augm/>
- **代码：** <https://github.com/bramgrooten/vla-augm>
- **入库日期：** 2026-10-14
- **线索来源：** [机器人越熟练，采集数据越要盯住失败｜附代码与项目入口](../blogs/wechat_embodied_station_34_papers_mulligan_2026-10-13.md)（具身智能小站，2026-10-13）
- **一句话说明：** PPO 后训练中只增强价值模块输入更利于视觉泛化，增强策略输入反而破坏训练。

## 开源状态

- **已开源**（步骤 2.5 核查，2026-10-14）：项目页链接的 GitHub 仓库可达（基于 RLinf）。

## 核心摘录（公众号转述，未核验原文表格）

- 增强加在哪个模块决定成败。
- 两种 VLA 与仿真基准。
- 指标：以原文为准。

## 对 wiki 的映射

- [paper-vla-augm-data-augmentation-post-training](../../wiki/entities/paper-vla-augm-data-augmentation-post-training.md)
- [失败导向采集与可组合世界动作模型：具身智能小站 10-13 期 34 篇阅读坐标](../../wiki/overview/embodied-station-2026-10-13-34-papers-technology-map.md)
