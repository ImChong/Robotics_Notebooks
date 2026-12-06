# RoboMo: Bridging Humanoid Motion Generation and Whole-Body Dynamics via a Motion-Tracker-Guided Differentiable World Model

- **类型：** paper
- **作者：** Chenhui Dong、Zhipeng Wang、Haozhe Xu、Wenhao Feng、Yifei Zhao、Yanmin Zhou、Bin He
- **机构：** 同济大学、自主智能无人系统全国重点实验室、上海人工智能实验室
- **提交日期：** 2026-12-03
- **论文：** [arXiv v1](https://arxiv.org/abs/2612.06159v1) · [PDF](https://arxiv.org/pdf/2612.06159v1) · [HTML](https://arxiv.org/html/2612.06159v1)
- **项目页：** [RoboMo](https://robo-mo.github.io/)（[归档](../sites/robomo.md)）
- **核对范围：** 通读 arXiv v1 PDF 的引言、相关工作、框架各模块、评测、消融和结论，重点核对图 2–3、6、9–10 及表 II、IV、V。
- **通读：** 已完成

## 技术摘录

1. 掩码潜扩散复用一个模型处理完整动作合成和有上下文的预测；映射：核心机制。
2. 世界模型通过已有跟踪策略的执行数据学预测，再用误差反传给生成器；映射：工程实践。
3. 表 II、IV 是双仿真器实验，真实 G1 主要展示动作；映射：实验与评测。

对应 [RoboMo](../../wiki/entities/paper-robomo.md)。
