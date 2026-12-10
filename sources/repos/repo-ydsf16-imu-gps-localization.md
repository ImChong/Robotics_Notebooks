# ydsf16/imu_gps_localization：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/ydsf16/imu_gps_localization
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓库主页与 `049021b3d8a7b1053c6536f18d1117a261639fe5` 提交下的 `README.md`、`LICENSE`、`CMakeLists.txt`、`package.xml`、`imu_gps_localizer/src/`（`imu_gps_localizer.cpp` / `initializer.cpp` / `imu_processor.cpp` / `gps_processor.cpp`）、`ros_wrapper/launch/imu_gps_localization.launch`、`ros_wrapper/src/localization_node.cpp` 与 `ros_wrapper/src/localization_wrapper.cpp`。
- **通读：** 已完成
- **核对的提交：** `049021b3d8a7b1053c6536f18d1117a261639fe5`
- **README：** https://github.com/ydsf16/imu_gps_localization/blob/049021b3d8a7b1053c6536f18d1117a261639fe5/README.md
- **维护方短描述：** Using error-state Kalman filter to fuse the IMU and GPS data for localization.
- **文档段落：** Overview、Dataset、License
- **核对结论：** 该仓库（`LICENSE` 与 `README.md` 声明 GPLv3，`package.xml` 为 `TODO`，GitHub 自动识别为 `NOASSERTION`）是基于误差状态卡尔曼滤波（ESKF）紧/松融合 IMU 与 GPS 数据的 C++14 / ROS 1（`catkin`）定位工程。算法核心库 `imu_gps_localizer_lib` 集成 `GeographicLib` 完成 WGS84 经纬高与局部 ENU 坐标转换，依次由 `Initializer`（静止重力对齐滚转/俯仰并等待同步 GPS 初始化原点）、`ImuProcessor`（15 维名义状态与误差状态协方差传播）及 `GpsProcessor`（含外参杆臂雅可比与卡尔曼更新）组成；ROS 封装节点 `imu_gps_localization_node` 订阅 `/imu/data` 与 `/fix` 并发布 `fused_path`。
- [README.md](https://github.com/ydsf16/imu_gps_localization/blob/049021b3d8a7b1053c6536f18d1117a261639fe5/README.md)
- [imu_gps_localizer/src/imu_gps_localizer.cpp](https://github.com/ydsf16/imu_gps_localization/blob/049021b3d8a7b1053c6536f18d1117a261639fe5/imu_gps_localizer/src/imu_gps_localizer.cpp)
- [ros_wrapper/src/localization_wrapper.cpp](https://github.com/ydsf16/imu_gps_localization/blob/049021b3d8a7b1053c6536f18d1117a261639fe5/ros_wrapper/src/localization_wrapper.cpp)
- [ros_wrapper/launch/imu_gps_localization.launch](https://github.com/ydsf16/imu_gps_localization/blob/049021b3d8a7b1053c6536f18d1117a261639fe5/ros_wrapper/launch/imu_gps_localization.launch)
