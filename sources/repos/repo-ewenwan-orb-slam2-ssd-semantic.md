# Ewenwan/ORB_SLAM2_SSD_Semantic：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/Ewenwan/ORB_SLAM2_SSD_Semantic
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交下的仓库目录结构、`README.md`、`perfect/CMakeLists.txt`、`perfect/include/RunDetect.h`、`perfect/src/RunDetect.cc`、`perfect/src/System.cc`、`perfect/Examples/RGB-D/my_rgbd.cc`、`realtime_dect_loc/src/main.cpp` 与 `tool/evaluate_ate.py`。
- **通读：** 已完成
- **核对的提交：** `6fcbfe3cb1731f64dff90bf3f4b00cf3b79d89d1`
- **README：** https://github.com/Ewenwan/ORB_SLAM2_SSD_Semantic/blob/6fcbfe3cb1731f64dff90bf3f4b00cf3b79d89d1/README.md
- **维护方短描述：** 动态语义SLAM 目标检测+VSLAM+光流/多视角几何动态物体检测+octomap地图+目标数据库
- **核对结论：** 该仓库是在 ORB-SLAM2 基础上扩展而成的 C++ 动态语义视觉 SLAM 工程，主体包含面向 SLAM 建图与语义融合的 `perfect/` 子工程以及面向独立 3D 目标检测定位验证的 `realtime_dect_loc/` 子工程。`perfect/` 将 `ncnn` 推理的 MobileNetV2-SSD-Lite 目标检测线程（`RunDetect`）、光流/多视角几何动态点过滤（`Flow`、`Geometry`）、2D-3D 语义目标融合（`Merge2d3d`、`MergeSG`）、目标数据库（`ObjectDatabase`）以及 `OctoMap` / `PCL` 稠密建图集成进 `ORB_SLAM2::System`，并构建链接图漾相机 SDK 的 `rgbd_ty` 可执行程序。仓库未提供顶层 `LICENSE` 文件且依赖图漾相机与第三方预编译库（DBoW2、g2o、ncnn）；本次仅做静态源码核对，未进行 CMake 编译或数据集/相机运行验证。
- [perfect/CMakeLists.txt](https://github.com/Ewenwan/ORB_SLAM2_SSD_Semantic/blob/6fcbfe3cb1731f64dff90bf3f4b00cf3b79d89d1/perfect/CMakeLists.txt)
- [perfect/src/RunDetect.cc](https://github.com/Ewenwan/ORB_SLAM2_SSD_Semantic/blob/6fcbfe3cb1731f64dff90bf3f4b00cf3b79d89d1/perfect/src/RunDetect.cc)
- [perfect/Examples/RGB-D/my_rgbd.cc](https://github.com/Ewenwan/ORB_SLAM2_SSD_Semantic/blob/6fcbfe3cb1731f64dff90bf3f4b00cf3b79d89d1/perfect/Examples/RGB-D/my_rgbd.cc)
- [realtime_dect_loc/src/main.cpp](https://github.com/Ewenwan/ORB_SLAM2_SSD_Semantic/blob/6fcbfe3cb1731f64dff90bf3f4b00cf3b79d89d1/realtime_dect_loc/src/main.cpp)
