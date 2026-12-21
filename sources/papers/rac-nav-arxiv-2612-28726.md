# RAC-Nav：拥挤环境中的社交导航评测 / RAC-Nav: Benchmarking and Improving Social Robot Navigation in Dynamic Human Environments

- **原文：** [arXiv:2612.28726v1](https://arxiv.org/pdf/2612.28726v1) · [作者项目或补充页](https://rac-nav.github.io/)。
- **作者：** Mengyang Li、Shengmin Song、Youquan Liu、Wenhui Wei 等。
- **核对范围：** arXiv v1 全 40 页，正文 §1–7 与 S1–S3（完整路线评测、案例诊断、实现与协议），及官方仓库 README 和 RAC-Harness 接口文档。
- **通读：** 已完成
- **未获得的独立材料或局限：** 项目站网页未取回；从 PDF 页内链接核实公开源码与数据入口，不等同于已运行。

## 技术与实验核对

上层异步给航点，本地层以 10 Hz 监管候选轨迹；区分导航到达率与没有机器人主动接触的安全到达率。

32 个场景、269 条路线、1,614 个回合。摘要的阻塞执行中，模型暂停仿真为 17.2%，实时为 6.3%；加入防护与异步缓存后实时 32.8%。这些是配对设置的仿真汇总，不是真机统计。

## 补充材料与公开实现

- 表 S7 的参数在与 32 个测试场景不相交的 City 开发场景确定；表 S10 的延迟注入同样是开发隔离实验。
- [官方仓库](https://github.com/SII-ESILab/RAC-Nav)提供合成输入的 SDK 接口检查与 UnrealZoo 逐回合评测，两者不能互换。README 明示 frozen v1.0 顶层 SR 实际为 Strict-SafeSR；纯到达采用 publication_metrics.SR。
- [公开数据](https://huggingface.co/datasets/SII-ESILab/RAC-NavBench)是 807 个环境条件、1,614 个任务，不是 1,614 个不同环境。GO2 附录独立 ROS 2 控制器 20 Hz，与防护 10 Hz 分开。
