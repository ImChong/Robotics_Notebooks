# JingwenWang95/DSP-SLAM：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/JingwenWang95/DSP-SLAM
- **入库日期：** 2026-12-10
- **核对范围：** `README.md`、`LICENSE`、`Dependencies.md`、`CMakeLists.txt`、`dsp_slam.cc`、`dsp_slam_mono.cc`、`extract_map_objects.py`、`deep_sdf/deep_sdf_decoder.py`、`deep_sdf/workspace.py`、`configs/config_maskrcnn.py`、`configs/config_pointpillars.py`（提交 `ed14d02a55401bfacdcce58547f3cb64a6fcbcbd`）。
- **通读：** 已完成
- **核对的提交：** `ed14d02a55401bfacdcce58547f3cb64a6fcbcbd`
- **README：** https://github.com/JingwenWang95/DSP-SLAM/blob/ed14d02a55401bfacdcce58547f3cb64a6fcbcbd/README.md
- **维护方短描述：** [3DV 2021] DSP-SLAM: Object Oriented SLAM with Deep Shape Priors
- **文档段落：** 论文与演示、前置依赖（C++17/Eigen 3.4/OpenCV/Pangolin/mmdetection3d）、构建脚本、KITTI/Freiburg/Redwood 运行与网格导出、GPLv3 许可与 FAQ
- **核对结论：** 该仓库为 3DV 2021 论文《DSP-SLAM: Object Oriented SLAM with Deep Shape Priors》的官方实现，在基于 ORB-SLAM2 改造的 C++17 SLAM 主体（`libDSP-SLAM.so`，`dsp_slam` 与 `dsp_slam_mono` 两个可执行入口）中通过 `pybind11::embed` 内嵌 Python 运行时，结合 Mask R-CNN（2D 实例分割）与 PointPillars/SECOND（3D 检测）以及 DeepSDF 隐式形状编码先验，联合优化相机位姿、背景稀疏路标点与前景物体 7-DoF 位姿及形状潜码。运行输出 `Cameras.txt`、`MapObjects.txt` 与 `MapPoints.txt`，随后由 `extract_map_objects.py` 调用 `MeshExtractor` 与 DeepSDF `Decoder` 执行 Marching Cubes 恢复物体网格并由 `visualize_map.py` 展示。项目沿用 ORB-SLAM2 的 GPL-3.0 协议发布，第三方组件清单详见 `Dependencies.md`（含 MIT 协议的 `deep_sdf` 与 BSD 协议的 `DBoW2`/`g2o`/`pybind11`）。
- [README.md](https://github.com/JingwenWang95/DSP-SLAM/blob/ed14d02a55401bfacdcce58547f3cb64a6fcbcbd/README.md)
- [CMakeLists.txt](https://github.com/JingwenWang95/DSP-SLAM/blob/ed14d02a55401bfacdcce58547f3cb64a6fcbcbd/CMakeLists.txt)
- [dsp_slam.cc](https://github.com/JingwenWang95/DSP-SLAM/blob/ed14d02a55401bfacdcce58547f3cb64a6fcbcbd/dsp_slam.cc)
- [extract_map_objects.py](https://github.com/JingwenWang95/DSP-SLAM/blob/ed14d02a55401bfacdcce58547f3cb64a6fcbcbd/extract_map_objects.py)
