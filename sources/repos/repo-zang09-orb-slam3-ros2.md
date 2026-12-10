# zang09/ORB_SLAM3_ROS2：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/zang09/ORB_SLAM3_ROS2
- **入库日期：** 2026-12-10
- **核对范围：** 在提交 `00c54335ccc010d74c1e24e336aa817604124947` 下通读 `README.md`、`CMakeLists.txt`、`package.xml`、`include/utility.hpp`、`src/monocular/mono.cpp`、`src/monocular/monocular-slam-node.cpp`、`src/monocular/monocular-slam-node.hpp`、`src/rgbd/rgbd.cpp`、`src/rgbd/rgbd-slam-node.cpp`、`src/rgbd/rgbd-slam-node.hpp`、`src/stereo/stereo.cpp`、`src/stereo-inertial/stereo-inertial.cpp`、`src/stereo-inertial/stereo-inertial-node.cpp` 与 `src/stereo-inertial/stereo-inertial-node.hpp`。
- **通读：** 已完成
- **核对的提交：** `00c54335ccc010d74c1e24e336aa817604124947`
- **README：** https://github.com/zang09/ORB_SLAM3_ROS2/blob/00c54335ccc010d74c1e24e336aa817604124947/README.md
- **维护方短描述：** ROS2 wrapping package for orbslam3 library
- **文档段落：** 部署或推理说明
- **核对结论：** 该仓库为 `ORB_SLAM3` 核心 C++ 库提供基于 `ament_cmake` 与 `rclcpp` 的 ROS 2（Foxy / Ubuntu 20.04 / OpenCV 4.2.0）封装包（包名 `orbslam3`），编译生成 `mono`、`rgbd`、`stereo` 与 `stereo-inertial` 四个可执行节点，并在 `config/` 下随仓附带 EuRoC、KITTI、TUM-VI、RealSense D435i/T265 等标定配置。封装包本身不内嵌 `ORB_SLAM3` 源码，需外部编译（README 推荐其配套仓 `zang09/ORB-SLAM3-STEREO-FIXED`）并按说明修改 `CMakeLists.txt` 的 `PYTHONPATH` 与 `CMakeModules/FindORB_SLAM3.cmake` 中的根目录路径。仓库根目录未提供 `LICENSE` 文件，但 `package.xml` 声明 `<license>MIT</license>`，而所链接的上游 `ORB_SLAM3` 核心库通常遵循 GPLv3 协议。

## 已核对的关键上游文件

- [CMakeLists.txt](https://github.com/zang09/ORB_SLAM3_ROS2/blob/00c54335ccc010d74c1e24e336aa817604124947/CMakeLists.txt)
- [package.xml](https://github.com/zang09/ORB_SLAM3_ROS2/blob/00c54335ccc010d74c1e24e336aa817604124947/package.xml)
- [src/stereo-inertial/stereo-inertial-node.cpp](https://github.com/zang09/ORB_SLAM3_ROS2/blob/00c54335ccc010d74c1e24e336aa817604124947/src/stereo-inertial/stereo-inertial-node.cpp)
- [src/rgbd/rgbd-slam-node.cpp](https://github.com/zang09/ORB_SLAM3_ROS2/blob/00c54335ccc010d74c1e24e336aa817604124947/src/rgbd/rgbd-slam-node.cpp)
