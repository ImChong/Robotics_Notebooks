# cvg/stereovit｜StereoViT 官方代码

- **类型：** repo
- **代码：** [官方仓库固定提交](https://github.com/cvg/stereovit/tree/29ce87e43586cb123fb9a26b0cd35007b3919455)
- **核对范围：** README、LICENSE、demo.py、stereovit/inference.py、stereovit/model/stereovit.py，以及 scripts 下训练和视差评测入口；静态核对，未运行模型或真机。
- **通读：** 已完成
- **许可：** 作者对 StereoViT 的代码和权重采用 CC BY-NC 4.0；内置 DINOv2 代码及其他上游组件另见仓库说明。
- **关联：** [论文归档](../papers/stereovit.md)

公开入口包括视差推理、深度和点云示例、视差评测与训练。作者模型卡列出 M、L 与 L-bench 三种权重；本次未逐个下载。公开仓未见能直接重跑论文中 Diffusion Policy 操作对照的完整训练和真机部署代码。
