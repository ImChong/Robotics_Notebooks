# Particle Swarm Optimization — ICNN 1995

- **作者：** James Kennedy、Russell Eberhart；ICNN 1995，pp. 1942–1948。
- **原文：** [IEEE DOI](https://doi.org/10.1109/ICNN.1995.488968) · [华盛顿大学镜像 PDF](https://faculty.washington.edu/paymana/swarm/kennedy95-ijcnn.pdf)。
- **通读：** 已完成
- **核对范围：** 七页扫描版（§§1–6、参考文献）。原 PDF 无文本层，逐页 OCR 辅助；SHA-256 `af61c5180e5d63fa57e8f601852f9173d3f88c779008d4a2b5f33bb53dd81e64`。
- **§§3.5–3.7：** 早期实现先判断方向，后改为按坐标差幅值调速；简化版保留旧速度，两项独立调用随机因子乘常数 2。试验还去掉旧速度或合并两个目标项，但没有把这些改法作为基线。原版的旧速度系数为 1，与后来的可调惯性权重不同。
- **§5：** 论文列出神经网络训练和 Schaffer f6 早期实验。后者成功找到所设目标的报告是该测试观察，不是任意目标上的全局最优保证。另见独立的 [SPSO-2011 源码核查](../repos/standard_pso_2011.md)，不是 1995 实现源码。
