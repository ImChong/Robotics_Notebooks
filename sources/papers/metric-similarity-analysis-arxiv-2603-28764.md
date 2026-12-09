# Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds

- **作者：** N. Alex Cayco-Gajic、Arthur Pellegrino（同等贡献；按字母顺序署名）
- **机构：** 巴黎高等师范学院、巴黎文理研究大学（École Normale Supérieure, PSL University），认知科学系和计算机科学系。
- **版本：** [arXiv:2603.28764v2](https://arxiv.org/abs/2603.28764v2)，2026-11-07；[全文 PDF](https://arxiv.org/pdf/2603.28764v2)
- **会议：** NeurIPS 2026 Main Track；悉尼 Best Paper，见[组委会公告](https://blog.neurips.cc/2026/12/08/neurips-2026-best-paper-awards/)。
- **核对范围：** v2 正文 §§1–4 及附录 A1–A3；含坐标与共形不变性、谱比、曲面积分与蒙特卡洛算法、rich/lazy、RNN/SSM、SDXL 及 ResNet18 切片实验。
- **通读：** 已完成

## 一手证据与映射

1. §2 与附录 A1：两模型在同一输入流形上的局部 Gram 矩阵作广义谱比比较。谱比度量各向异性；逐点正比例的两张度量图给出零距离，只有在共形等价类上才是真距离。
2. 附录 A2：可用求积权重或按流形体积测度采样估计距离。依赖完整函数或可微拟合，不直接由稀疏激活表自动恢复输入流形。宽稳定的分数不表示原始雅可比无秩亏。
3. §3 与 A3：同任务下可区分 rich/lazy 和两类工作记忆模型，稳定扩散结果只针对四个提示嵌入张成的二维切片。没有真机控制或任务性能证据。

## 代码状态

附录 A2.1 说明计划发布支持 PyTorch/JAX 的包；论文全文和组委会公告未提供可核验的作者运行入口。复查 [NeurIPS 海报条目](https://neurips.cc/virtual/2026/poster/150840) 未发现运行包链接；[OpenReview 条目](https://openreview.net/forum?id=evbVz4WWXN) 有访问验证，不能据其确认附件。索引线索中的 GitHub 仓库仍无法公开核验；第三方 SPD Learn 示例不能当作论文实验原仓或权重。以论文算法图记录已核实流程，不伪造源码时序。

- **wiki 映射：** [MSA 实体页](../../wiki/entities/paper-metric-similarity-analysis.md)
