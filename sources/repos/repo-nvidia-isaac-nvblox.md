# nvidia-isaac/nvblox：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/nvidia-isaac/nvblox
- **入库日期：** 2026-12-10
- **核对范围：** 在提交 `5bd2d73d` 核对 `README.md`、`LICENSE.md`、`CMakeLists.txt`、`nvblox_torch/pyproject.toml`、`nvblox_torch/setup.py`、`nvblox_torch/nvblox_torch/mapper.py`、`nvblox/include/nvblox/mapper/mapper.h`、`executables/src/fuser/fuse_3dmatch.cpp`、`executables/src/fuser/fuser.cpp` 与 `docker/run_docker.sh`
- **通读：** 已完成
- **核对的提交：** `5bd2d73da901ce0ba279c997a4c1f9f632b9309c`
- **README：** https://github.com/nvidia-isaac/nvblox/blob/5bd2d73da901ce0ba279c997a4c1f9f632b9309c/README.md
- **维护方短描述：** A GPU-accelerated TSDF and ESDF library for robots equipped with RGB-D cameras.
- **核对结论：** 该仓库（版本 `0.0.10`，Apache-2.0 许可）是 NVIDIA 开源的 CUDA GPU 加速实时三维重建库，聚焦于面向机器人导航与避障的 TSDF、占据栅格、特征体素与 2D/3D ESDF 增量构建，并提供 C++ 核心库（`nvblox`）、数据集融合可执行程序（`executables/`，如 `fuse_3dmatch` 调用 `CameraFuser` 与 `MultiMapper`）、可选可视化渲染器（`nvblox_renderer`）以及 PyTorch 绑定包 `nvblox_torch`（通过 `Mapper` 暴露 `add_depth_frame`、`add_color_frame`、`add_feature_frame`、`update_esdf` 与 `update_color_mesh`）。CMake 顶层构建要求 `>=3.22.1` 与 CUDA 工具链；`nvblox_torch` 依赖 `torch<=2.9.1`、`numpy>=1.24,<1.27` 与 `open3d` 等；ROS 2 集成节点则独立托管在 Isaac ROS nvblox 文档体系中。
- [README.md](https://github.com/nvidia-isaac/nvblox/blob/5bd2d73da901ce0ba279c997a4c1f9f632b9309c/README.md)
- [CMakeLists.txt](https://github.com/nvidia-isaac/nvblox/blob/5bd2d73da901ce0ba279c997a4c1f9f632b9309c/CMakeLists.txt)
- [nvblox/include/nvblox/mapper/mapper.h](https://github.com/nvidia-isaac/nvblox/blob/5bd2d73da901ce0ba279c997a4c1f9f632b9309c/nvblox/include/nvblox/mapper/mapper.h)
- [nvblox_torch/nvblox_torch/mapper.py](https://github.com/nvidia-isaac/nvblox/blob/5bd2d73da901ce0ba279c997a4c1f9f632b9309c/nvblox_torch/nvblox_torch/mapper.py)
