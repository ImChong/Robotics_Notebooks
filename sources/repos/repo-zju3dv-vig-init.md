# zju3dv/vig-init：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/zju3dv/vig-init
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `e53d440fc15c3572e7819d407a53c835f16d0551` 下的 `README.md`、`CMakeLists.txt`、`src/vig_initializer.cpp`、`src/imu_initializer.cpp`、`example/main.cpp`、`example/euroc_data_stream.cpp` 与 `example/opencv_image.cpp`。
- **通读：** 已完成
- **核对的提交：** `e53d440fc15c3572e7819d407a53c835f16d0551`
- **README：** https://github.com/zju3dv/vig-init/blob/e53d440fc15c3572e7819d407a53c835f16d0551/README.md
- **维护方短描述：** Rapid and Robust Monocular Visual-Inertial Initialization with Gravity Estimation via Vertical Edges
- **核对结论：** 该仓库为 IROS 2019 论文《Rapid and Robust Monocular Visual-Inertial Initialization with Gravity Estimation via Vertical Edges》的官方 C++17 实现（Apache-2.0 许可），聚焦单目视觉-惯性 SLAM（VINS）的快速鲁棒初始化。核心类 `VigInitializer`（`src/vig_initializer.cpp`）继承自依赖子模块 `slamtools` 的 `Initializer`，在每帧到来时通过 `frame->detect_segments()` 提取图像直线段，达到最小帧数后依次运行纯视觉 SfM 初始化（`init_sfm()`）与 `ImuInitializer::init()`（完成陀螺仪零偏求解、利用垂直结构边缘 `refine_gravity_via_visual` 辅助/精化重力方向、尺度恢复及滑窗三角化）。仓库附带基于 EuRoC 数据集与 OpenCV 3 LSD 线段检测的示例入口 `example/main.cpp`（依赖 Eigen、Ceres Solver 与 OpenCV >= 3.0 且 < 4.0）；本次核对为静态源码阅读，未拉取子模块或执行 CMake 编译与 EuRoC 序列测试。
- [README.md](https://github.com/zju3dv/vig-init/blob/e53d440fc15c3572e7819d407a53c835f16d0551/README.md)
- [src/vig_initializer.cpp](https://github.com/zju3dv/vig-init/blob/e53d440fc15c3572e7819d407a53c835f16d0551/src/vig_initializer.cpp)
- [src/imu_initializer.cpp](https://github.com/zju3dv/vig-init/blob/e53d440fc15c3572e7819d407a53c835f16d0551/src/imu_initializer.cpp)
- [example/main.cpp](https://github.com/zju3dv/vig-init/blob/e53d440fc15c3572e7819d407a53c835f16d0551/example/main.cpp)
