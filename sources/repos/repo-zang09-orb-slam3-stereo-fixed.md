# zang09/ORB-SLAM3-STEREO-FIXED：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/zang09/ORB-SLAM3-STEREO-FIXED
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `f8ac79153b103dd44f7ea3cf2a1a4aea10b18483` 下的 `README.md`、`LICENSE`、`build.sh`、`CMakeLists.txt`、`Examples/Stereo/stereo_euroc.cc` 与 `evaluation/evaluate_ate_scale.py`。
- **通读：** 已完成
- **核对的提交：** `f8ac79153b103dd44f7ea3cf2a1a4aea10b18483`
- **README：** https://github.com/zang09/ORB-SLAM3-STEREO-FIXED/blob/f8ac79153b103dd44f7ea3cf2a1a4aea10b18483/README.md
- **维护方短描述：** Fixed version of ORB-SLAM3 stereo mode
- **核对结论：** 该仓库为 `UZ-SLAMLab/ORB_SLAM3` 的工程修复分支（GPL-3.0 许可），在原版基础上将编译标准由 C++11 升级至 C++14、适配 Ubuntu 20.04 / OpenCV 4.2.0 / ROS2 Foxy 环境，并修复了已校正（Rectified）双目相机模式启动时的异常报错。构建入口为根目录 `build.sh`（依次编译内置 `Thirdparty/DBoW2`、`Thirdparty/g2o`、`Thirdparty/Sophus`、解压 `Vocabulary/ORBvoc.txt.tar.gz`，随后通过 `CMakeLists.txt` 生成核心动态库 `lib/libORB_SLAM3.so` 及 `Examples/` / `Examples_old/` 下的单目、双目、RGB-D 与视觉惯性可执行程序）。核心双目调用链路如 `Examples/Stereo/stereo_euroc.cc` 所示，通过实例化 `ORB_SLAM3::System`（`System::STEREO`）并循环调用 `SLAM.TrackStereo` 完成跟踪、建图与轨迹保存；本次核对为静态检查，未执行 CMake 编译或数据集测试。
- [README.md](https://github.com/zang09/ORB-SLAM3-STEREO-FIXED/blob/f8ac79153b103dd44f7ea3cf2a1a4aea10b18483/README.md)
- [build.sh](https://github.com/zang09/ORB-SLAM3-STEREO-FIXED/blob/f8ac79153b103dd44f7ea3cf2a1a4aea10b18483/build.sh)
- [CMakeLists.txt](https://github.com/zang09/ORB-SLAM3-STEREO-FIXED/blob/f8ac79153b103dd44f7ea3cf2a1a4aea10b18483/CMakeLists.txt)
- [Examples/Stereo/stereo_euroc.cc](https://github.com/zang09/ORB-SLAM3-STEREO-FIXED/blob/f8ac79153b103dd44f7ea3cf2a1a4aea10b18483/Examples/Stereo/stereo_euroc.cc)
