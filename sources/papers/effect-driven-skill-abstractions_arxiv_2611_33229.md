# Effect-Driven Skill Abstractions for Offline Reinforcement Learning

- **版本：** arXiv:2611.33229v1；提交时间 11 月 24 日（arXiv UTC 日期）
- **作者／机构：** Burcu Kılıç 等；博阿齐奇大学、因斯布鲁克大学、中东技术大学
- **核对日期：** 2026-11-30
- **核对范围：** 官方 PDF 主文 §1–6，附录目标选择、码本、分块和可复现训练配置；公开项目页可访问；论文提到基于 OGBench 的实验代码，本次未核实本文专用可运行仓库。
- **通读：** 已完成

- [原文入口](https://arxiv.org/abs/2611.33229v1) · [PDF](https://arxiv.org/pdf/2611.33229v1) · [HTML](https://arxiv.org/html/2611.33229v1)
- [作者提供的入口](https://burcukilic.github.io/projects/effect-driven-skill-abstractions/)

## 原文定位

- **研究问题：** 动作重建好的代码未必能区分同一个状态下可到达的不同结果。
- **方法链路：** 离线状态与动作片段 → 量化技能码 → 预测后续状态 → 训练底层解码与高层离线策略 → 执行连续动作。
- **证据口径：** 在 OGBench 导航和操作、D4RL Kitchen 与 Push-T 中比较 D-GCIQL、D-QRL 等；论文消融码本长度、分块步数、状态输入及对照的归一化码本困惑度。
- **复现边界：** 依赖离线数据覆盖与状态表示，效果监督无法凭空产生未见可达状态；状态可观测假设比图像部署强。
