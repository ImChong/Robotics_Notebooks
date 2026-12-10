# Cc19245/LVI-SAM-Easyused：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/Cc19245/LVI-SAM-Easyused
- **入库日期：** 2026-12-10
- **核对范围：** 在提交 `7b73b0de` 核对 `README.md`、`README_CN.md`、`LICENSE`、`CMakeLists.txt`、`package.xml`、`launch/run.launch`、`launch/run_official.launch`、`src/visual_odometry/visual_estimator/estimator.h`、`estimator.cpp` 与 `estimator_node.cpp`
- **通读：** 已完成
- **核对的提交：** `7b73b0de6d18aacbf25fd7a7a432860eebeb957e`
- **README：** https://github.com/Cc19245/LVI-SAM-Easyused/blob/7b73b0de6d18aacbf25fd7a7a432860eebeb957e/README.md
- **维护方短描述：** LVI-SAM for easier using (更简单的使用LVI-SAM的方法)
- **核对结论：** 该仓库是在原始 LVI-SAM 基础上专门重构外参及 IMU 轴向配置的 ROS1（Catkin）激光-视觉-惯导紧耦合 SLAM 代码库，用户只需配置 `T_imu_lidar`、`T_imu_camera` 与 `yawAxis`/`pitchAxis`/`rollAxis` 即可适配 M2DGR、UrbanNav、KITTI raw、手持设备等第三方数据集。`CMakeLists.txt` 通过编译宏 `-DIF_OFFICIAL=0/1` 在本仓库修改版与原版官方 LVI-SAM 代码间切换，编译生成 7 个 ROS 节点可执行文件（3 个 VIO 节点与 4 个 LIO 节点），依赖 PCL、OpenCV、Ceres、GTSAM、OpenMP 与 Boost。项目保留原始 BSD-3-Clause 许可，官方测试环境为 Ubuntu 18.04 + ROS Melodic（README 另推荐 `new` 分支以获取同步更新的最新 LIO-SAM 修复及 KAIST 数据集支持）。
- [README.md](https://github.com/Cc19245/LVI-SAM-Easyused/blob/7b73b0de6d18aacbf25fd7a7a432860eebeb957e/README.md)
- [CMakeLists.txt](https://github.com/Cc19245/LVI-SAM-Easyused/blob/7b73b0de6d18aacbf25fd7a7a432860eebeb957e/CMakeLists.txt)
- [launch/run.launch](https://github.com/Cc19245/LVI-SAM-Easyused/blob/7b73b0de6d18aacbf25fd7a7a432860eebeb957e/launch/run.launch)
- [src/visual_odometry/visual_estimator/estimator_node.cpp](https://github.com/Cc19245/LVI-SAM-Easyused/blob/7b73b0de6d18aacbf25fd7a7a432860eebeb957e/src/visual_odometry/visual_estimator/estimator_node.cpp)
