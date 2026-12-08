# ReMoMask: Retrieval-Augmented Masked Motion Generation

- **原文：** [arXiv:2508.02605v2](https://arxiv.org/abs/2508.02605v2) · [HTML](https://arxiv.org/html/2508.02605v2) · [PDF，13 页](https://arxiv.org/pdf/2508.02605v2)。首次提交 2025-08-04，v2 修订 2025-10-04；[ECCV 2026 论文集章节（DOI）](https://doi.org/10.1007/978-3-032-37553-7_7)。
- **作者与单位：** Zhengdao Li、Siheng Wang、Zeyu Zhang、Hao Tang；北京大学、江苏大学。
- **项目：** [作者项目页与样例](https://aigeeksgroup.github.io/ReMoMask/)。
- **代码与权重：** [官方代码及检查复现边界](../repos/aigeeksgroup-remomask.md)。
- **核对范围：** 2026-12-08，通读开放的 arXiv v2 正文，包括算法 1、图 1–2、表 1–5，并核对 PDF 末尾用户研究、局限、可视化（图 3–7）；ECCV 出版页仅作题录核对。未重跑模型。
- **通读：** 已完成

## 结果口径

正文表 1 的 HumanML3D FID 为 0.099，而表 4 消融完整行给出 0.411，不能合并作同一次实验；官方 README 另写 0.095。按同一表做比较：HumanML3D 表 1 的 Top-1 R-Precision 为 0.531，而 MoMask 为 0.521；FID 并不是表 1 最优。KIT-ML 表 2 为 0.138，对照 MoMask 为 0.204。摘要的相对提升不作为可复算的统一结论。
