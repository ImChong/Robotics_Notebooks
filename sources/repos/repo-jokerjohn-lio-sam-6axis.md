# JokerJohn/LIO_SAM_6AXIS：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/JokerJohn/LIO_SAM_6AXIS
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `d4318f70ef2e04dbe6e4b9d42a805140d41f09f7` 下的 `README.md`、`Dockerfile`、`LIO-SAM-6AXIS/CMakeLists.txt`、`LIO-SAM-6AXIS/package.xml`、`LIO-SAM-6AXIS/launch/include/module_loam.launch`、`LIO-SAM-6AXIS/launch/fp_outdoors.launch`、`LIO-SAM-6AXIS/launch/test_vlp16.launch`、`LIO-SAM-6AXIS/src/simpleGpsOdom.cpp`、`LIO-SAM-6AXIS/scripts/lio_loop_batch.py` 与 `rviz_satellite/`。
- **通读：** 已完成
- **核对的提交：** `d4318f70ef2e04dbe6e4b9d42a805140d41f09f7`
- **README：** https://github.com/JokerJohn/LIO_SAM_6AXIS/blob/d4318f70ef2e04dbe6e4b9d42a805140d41f09f7/README.md
- **维护方短描述：** LIO_SAM for 6-axis IMU and GNSS
- **核对结论：** 该仓库基于原版 `TixiaoShan/LIO-SAM` 进行工程化改造，核心针对仅输出角速度与加速度的 6 轴 IMU 以及低成本原始 GNSS（`sensor_msgs/NavSatFix`）进行适配，移除对 `robot_localization` 节点的强依赖并内置 `GeographicLib` 完成 LLA 到 ENU 局部笛卡尔坐标转换。系统在 ROS1（Dockerfile 基于 Ubuntu 18.04 + ROS Melodic + GTSAM 4.0.2）下通过 `catkin build` 构建出 `lio_sam_6axis_imuPreintegration`、`lio_sam_6axis_imageProjection`、`lio_sam_6axis_featureExtraction`、`lio_sam_6axis_mapOptmization` 与 `lio_sam_6axis_gpsOdometry` 五个节点，并附带 `rviz_satellite`（Apache-2.0）用于卫星底图叠加与 `/lio_sam_6axis/save_map` 服务。需注意 README 于 2025-05-23 提示作者建议迁移至其后续项目 `MS-Mapping`；`LIO-SAM-6AXIS/package.xml` 的 `<license>` 字段仍为 `TODO`，仓库级许可未显式声明（内置 `GeographicLib` 与 `rviz_satellite` 各有其协议）。本次核对为静态检查，未构建 Docker 或运行 rosbag 测试。
- [README.md](https://github.com/JokerJohn/LIO_SAM_6AXIS/blob/d4318f70ef2e04dbe6e4b9d42a805140d41f09f7/README.md)
- [LIO-SAM-6AXIS/CMakeLists.txt](https://github.com/JokerJohn/LIO_SAM_6AXIS/blob/d4318f70ef2e04dbe6e4b9d42a805140d41f09f7/LIO-SAM-6AXIS/CMakeLists.txt)
- [LIO-SAM-6AXIS/launch/include/module_loam.launch](https://github.com/JokerJohn/LIO_SAM_6AXIS/blob/d4318f70ef2e04dbe6e4b9d42a805140d41f09f7/LIO-SAM-6AXIS/launch/include/module_loam.launch)
- [LIO-SAM-6AXIS/src/simpleGpsOdom.cpp](https://github.com/JokerJohn/LIO_SAM_6AXIS/blob/d4318f70ef2e04dbe6e4b9d42a805140d41f09f7/LIO-SAM-6AXIS/src/simpleGpsOdom.cpp)
