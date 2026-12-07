# DiffusionPOND: Scalable and Online Reinforcement Learning for Few-step Diffusion Models

- **作者：** Zhenglin Cheng、Peng Sun、Jun Xie、Jiacheng Liu、Jiaming Liu、Jiaqi Wang、Tao Lin。
- **机构：** 浙江大学、上海创智学院（SII）、西湖大学、腾讯、MBZUAI。
- **论文：** [arXiv 2612.03900v1](https://arxiv.org/abs/2612.03900v1)，2026-12-02；[HTML](https://arxiv.org/html/2612.03900v1) · [PDF](https://arxiv.org/pdf/2612.03900v1)。
- **作者项目页：** [DiffusionPOND](https://zhenglin-cheng.com/diffusion_pond/)。
- **查阅日期：** 2026-12-07。
- **通读：** 已完成
- **核对范围：** v1 49 页正文和附录 A–D。方法见 §3 和附录 D；评测见表 1–6、附录 B 与作者演示。

| 原文位置 | 证据 |
|---|---|
| §3 | EMA 参考策略按提示采样；黑盒奖励只负责排序；学习正负扩散分布的分数估计；用混合反向 KL 近似更新在线生成器 |
| 表 2 | 文生图的顺序对照：40 次模型求值后再蒸馏至 4 次，ImageReward 1.422 → 1.293；先蒸馏再训练为 0.526 → 1.346 |
| 表 3 | Wan2.1 1.3B 的 4-NFE rCM 初始 83.70，DiffusionPOND 84.25，VBench 提升 0.55 分 |
| 表 5、附录 B.2 | 100 个 VidProM 提示，交换对照视频呈现顺序，Gemini 3.8 Flash 对四个维度评分；20.1% 是评分相对增幅，不是人类胜率 |
| §4.3–4.5、附录 B.3–B.5 | 视听与自回归扩展，以及采样数、正负集、参考更新和多样性的对照 |

对应：[DiffusionPOND 知识详情](../../wiki/entities/paper-diffusionpond.md)。
