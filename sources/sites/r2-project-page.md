# R² 官方项目页

- **类型：** site
- **链接：** [R² 英文](https://dengh293.github.io/r2-project-page/) · [官方中文页](https://dengh293.github.io/r2-project-page/zh/)
- **论文：** [arXiv:2612.37025v1](https://arxiv.org/abs/2612.37025v1) · [论文归档](../papers/r2_arxiv_2612_37025.md)
- **代码：** [DengH293/R2](https://github.com/DengH293/R2) · [源码归档](../repos/r2-registration.md)
- **权重：** [Dh293/R2](https://huggingface.co/Dh293/R2)
- **核对范围：** 2026-12-27 实际打开官网页，核查页首、Architecture、Training Objective、Inference Self-Verification、Benchmarks、BibTeX、页尾链接与源码入口；3D 交互 WebGL 未实际操作。
- **通读：** 已完成

项目页按 Input / Shared frame / Matches / Alignment 展示 3D 配准证据。有训练跨视图角度监督及 TTA 自校核的解释；单次演示可用全部体素化采样点，与论文定量表每视角1500点不同。项目页和代码 README 标注 ICLR 2027；OpenReview 超出 arXiv 正文的附录未访问成功，不据此扩展定量结论。页面确认提供 GitHub 代码链接，仓库再引出 HF 权重、训练和评测入口；项目页示例 Kitchen 15.9% overlap、门控初次残差阈值0.020，与公开 TTA 代码对应，但该数值不是所有场景的配准置信保证。

2026-12-31 复核：读取中英文 HTML 全部可提取正文、表格与摘要。项目页源码 [40a7eef6](https://github.com/DengH293/r2-project-page/commit/40a7eef6cb645d1d73cfcff2470d07043c329fcb) 于 12-27 加入中文页面及语言切换；两个语言版本的 Original 权重指标一致。交互例独立全点云前向且不使用 TTA，而定量基准每视图1500锚点；未执行 WebGL 交互。OpenReview PDF 本次仍返回 403，arXiv 当前仍 v1。

- [R² 主论文详情](../../wiki/entities/paper-r2-registration.md)
