# EndlessLoops/ORB_SLAM3_ROS2：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/EndlessLoops/ORB_SLAM3_ROS2
- **入库日期：** 2026-12-10
- **核对范围：** `README.md`、`CMakeLists.txt`、`package.xml`、`CMakeModules/FindORB_SLAM3.cmake`、`include/utility.hpp`、`src/monocular/*`、`src/rgbd/*`、`src/stereo-inertial/*`（提交 `e53eed49b7c472c23faa0354952805f705048092`）。
- **通读：** 已完成
- **核对的提交：** `e53eed49b7c472c23faa0354952805f705048092`
- **README：** https://github.com/EndlessLoops/ORB_SLAM3_ROS2/blob/e53eed49b7c472c23faa0354952805f705048092/README.md
- **维护方短描述：** ROS2 wrapping package for orbslam3 library
- **文档段落：** Humble 测试说明、前置依赖、编译步骤、四模式运行命令与 ros1_bridge 播放示例
- **核对结论：** 该仓库是基于 `zang09/ORB_SLAM3_ROS2` 衍生的 ROS 2 封装包（包名 `orbslam3`），补充了 Ubuntu 22.04 + ROS Humble + OpenCV 4.5.4 的适配验证说明，并在 `CMakeLists.txt` 中构建 `mono`、`rgbd`、`stereo` 与 `stereo-inertial` 四个 C++ 可执行节点。节点外部链接已预编译的 `ORB_SLAM3` 共享库（通过 `CMakeModules/FindORB_SLAM3.cmake` 按 `ORB_SLAM3_ROOT_DIR` 查找头文件与 `DBoW2`/`g2o`），通过 `cv_bridge` 与 `message_filters` 订阅图像和 IMU 话题后驱动 `ORB_SLAM3::System` 跟踪并在析构时保存 `KeyFrameTrajectory.txt`。仓库根目录未含 `LICENSE` 文件，仅在 `package.xml` 声明 `MIT`，实际部署需同时遵守所链接的 ORB-SLAM3（GPLv3）许可约束。
- [README.md](https://github.com/EndlessLoops/ORB_SLAM3_ROS2/blob/e53eed49b7c472c23faa0354952805f705048092/README.md)
- [CMakeLists.txt](https://github.com/EndlessLoops/ORB_SLAM3_ROS2/blob/e53eed49b7c472c23faa0354952805f705048092/CMakeLists.txt)
- [src/stereo-inertial/stereo-inertial-node.cpp](https://github.com/EndlessLoops/ORB_SLAM3_ROS2/blob/e53eed49b7c472c23faa0354952805f705048092/src/stereo-inertial/stereo-inertial-node.cpp)
- [src/rgbd/rgbd-slam-node.cpp](https://github.com/EndlessLoops/ORB_SLAM3_ROS2/blob/e53eed49b7c472c23faa0354952805f705048092/src/rgbd/rgbd-slam-node.cpp)
