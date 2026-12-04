# PACE: Progress Actively-internalized Conditioning Execution for Long-horizon Manipulation

- **来源：** arXiv:2612.04051v1，2026-12-02（UTC）；作者标注 NeurIPS 2026。
- **作者：** Fei Ni、Zhuo Chen、Xianze Yao、Zerui Chen、Changrui Chen、Yifu Yuan、Shan Luo、Jianye Hao、Jiankang Deng（伦敦帝国理工学院、伦敦国王学院）。
- **原文：** [arXiv](https://arxiv.org/abs/2612.04051v1) · [PDF](https://arxiv.org/pdf/2612.04051v1) · [HTML](https://arxiv.org/html/2612.04051v1) · [官方项目页](https://pace-embodied-robotics.github.io/)。
- **核对范围：** 20 页 PDF 正文及附录 A–E；式 1–6、表 1–9、演示标注来源、真机训练规模和执行监控边界。
- **通读：** 已完成

附录 B.3 的失败审计使用三段绝对残差均值与 0.04 阈值，用于诊断而非控制；公开仓发布版用单侧短缺累积与停滞计数，报告的是不同检测口径。公开版重训 LIBERO 模型 98.6%，不能记作原文 98.7% 的独立复现。正文 §4.1 笼统称 500 次评测；附录 C.1 的具体协议是每套 10 项 × 50 次。

- **映射：** [PACE](../../wiki/entities/paper-pace-progress-conditioned-execution.md) · [源码与权重归档](../repos/pace-progress-conditioned-execution.md)。
