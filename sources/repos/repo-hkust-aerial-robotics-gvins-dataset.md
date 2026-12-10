# HKUST-Aerial-Robotics/GVINS-Dataset：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/HKUST-Aerial-Robotics/GVINS-Dataset
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、完整文件树（共 14 个对象）、`README.md`、`LICENSE`、`toolkit/package.xml`、`toolkit/CMakeLists.txt`、`toolkit/src/bag2rinex.cpp` 与 `toolkit/src/bag2rtk_solution.cpp`（提交 `3724cbd545`）。
- **通读：** 已完成
- **核对的提交：** `3724cbd54550c2fe677e326b92ef5a396e1f8027`
- **README：** https://github.com/HKUST-Aerial-Robotics/GVINS-Dataset/blob/3724cbd54550c2fe677e326b92ef5a396e1f8027/README.md
- **维护方短描述：** A dataset containing synchronized visual, inertial and GNSS raw measurements.
- **文档段落：** 数据入口说明
- **核对结论：** 该仓库为香港科技大学空中机器人实验室（HKUST Aerial Robotics Group）发布的 GVINS（GNSS-Visual-Inertial Navigation System）同步多传感器数据集及配套 ROS1 数据提取工具包。数据集本体以 rosbag 形式托管于 Hugging Face（`sports_field` 22.0GB、`complex_environment` 17.3GB、`urban_driving` 35.9GB），采集自硬件同步的 VI-Sensor（20Hz 双目 MT9V034 + 200Hz ADIS16448 IMU）与经由 0.2Hz PPS 脉冲硬触发对齐的 u-blox ZED-F9P RTK GNSS 接收机（10Hz 原始伪距/星历/PVT）。仓库内置了传感器标定参数（`data/visensor_parameters/`）、RINEX 广播星历（`data/ephemeris_rinex/`）及基于 Catkin 与 `gnss_comm` 的 `gvins_dataset_toolkit` C++ 工具包（`bag2rinex` 与 `bag2rtk_solution`）。许可方面，数据集总体采用 CC-BY-NC-SA-4.0 非商业共享协议，而 `toolkit/package.xml` 中工具包单独声明为 `GPLv3`。本次核对仅基于静态源码与配置文件，未下载大体积 rosbag 或编译运行工具节点。
- [README.md](https://github.com/HKUST-Aerial-Robotics/GVINS-Dataset/blob/3724cbd54550c2fe677e326b92ef5a396e1f8027/README.md)
- [toolkit/CMakeLists.txt](https://github.com/HKUST-Aerial-Robotics/GVINS-Dataset/blob/3724cbd54550c2fe677e326b92ef5a396e1f8027/toolkit/CMakeLists.txt)
- [toolkit/src/bag2rinex.cpp](https://github.com/HKUST-Aerial-Robotics/GVINS-Dataset/blob/3724cbd54550c2fe677e326b92ef5a396e1f8027/toolkit/src/bag2rinex.cpp)
- [toolkit/src/bag2rtk_solution.cpp](https://github.com/HKUST-Aerial-Robotics/GVINS-Dataset/blob/3724cbd54550c2fe677e326b92ef5a396e1f8027/toolkit/src/bag2rtk_solution.cpp)
