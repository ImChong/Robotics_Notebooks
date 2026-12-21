# RAC-Nav：拥挤环境中的社交导航评测 / RAC-Nav: Benchmarking and Improving Social Robot Navigation in Dynamic Human Environments

- **原文：** [arXiv:2612.28726v1](https://arxiv.org/abs/2612.28726v1) · [作者项目或补充页](https://rac-nav.github.io/)。
- **作者：** Mengyang Li、Shengmin Song、Youquan Liu、Wenhui Wei 等。
- **核对范围：** arXiv 摘要和可读 PDF 索引摘录；不能视为全文与附录通读。
- **通读：** 未完成
- **未获得的独立材料或局限：** 官方全文与作者项目页未能读到；未核对 40 页全文、补充章节和完整硬件协议，不标满分。

## 技术与实验核对

上层异步给航点，本地层以 10 Hz 监管候选轨迹；区分导航到达率与没有机器人主动接触的安全到达率。

32 个场景、269 条路线、1,614 个回合。摘要的阻塞执行中，模型暂停仿真为 17.2%，实时为 6.3%；加入防护与异步缓存后实时 32.8%。这些是配对设置的仿真汇总，不是真机统计。
