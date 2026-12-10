# LMD0311/PointMamba：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/LMD0311/PointMamba
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、`README.md`、`LICENSE`、`requirements.txt`、`docs/USAGE.md`、`main.py`、`main_vis.py`、`tools/runner.py`、`tools/runner_pretrain.py`、`tools/runner_finetune.py`、`models/point_mamba_scan.py`、`extensions/chamfer_dist/setup.py`、`extensions/emd/setup.py` 与 `mamba/setup.py`（提交 `80858e096e`）。
- **通读：** 已完成
- **核对的提交：** `80858e096e33ff7470640fe1f2132e5c1e667074`
- **README：** https://github.com/LMD0311/PointMamba/blob/80858e096e33ff7470640fe1f2132e5c1e667074/README.md
- **维护方短描述：** \[NeurIPS 2024\] PointMamba: A Simple State Space Model for Point Cloud Analysis
- **文档段落：** 入门指引、数据入口说明、引用信息
- **核对结论：** PointMamba（NeurIPS 2024）是将状态空间模型（SSM / Mamba）迁移至三维点云分析的 PyTorch 开源实现，通过空间填充曲线（如 Hilbert 序列化）将点云几何块排序并送入非层次化 Mamba 编码器以实现线性计算复杂度下的全局建模。工程采用统一入口 `main.py` 按 CLI 参数分派至 `tools/runner_pretrain.py`（ShapeNet 自监督预训练 + LinearSVC 特征评估）、`tools/runner_finetune.py`（ModelNet40 / ScanObjectNN 分类微调）或测试管线（`main_vis.py` 与 `tools/runner.py` 面向重建可视化）。环境依赖 PyTorch（文档实测 1.13.1 + CUDA 11.7）、`open3d==0.18.0`、`timm==0.4.5`、`pointnet2_ops`、`KNN_CUDA`、`causal-conv1d` 以及仓内定制编译的 CUDA 扩展 `chamfer`、`emd_cuda` 与 `selective_scan_cuda`（`mamba/`）。仓库采用 Apache-2.0 协议开源，本次核对仅基于静态源码阅读，未执行 CUDA 扩展编译或训练评测。
- [README.md](https://github.com/LMD0311/PointMamba/blob/80858e096e33ff7470640fe1f2132e5c1e667074/README.md)
- [main.py](https://github.com/LMD0311/PointMamba/blob/80858e096e33ff7470640fe1f2132e5c1e667074/main.py)
- [tools/runner_finetune.py](https://github.com/LMD0311/PointMamba/blob/80858e096e33ff7470640fe1f2132e5c1e667074/tools/runner_finetune.py)
- [models/point_mamba_scan.py](https://github.com/LMD0311/PointMamba/blob/80858e096e33ff7470640fe1f2132e5c1e667074/models/point_mamba_scan.py)
