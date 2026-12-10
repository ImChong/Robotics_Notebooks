# CruxDevStuff/allan_ros2：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/CruxDevStuff/allan_ros2
- **入库日期：** 2026-12-10
- **核对范围：** `README.md`、`LICENSE`、`CMakeLists.txt`、`package.xml`、`config/config.yaml`、`launch/allan_node.py`、`include/allan_ros2/*.hpp`、`src/allan_node_main.cc`、`src/allan_node.cc`、`src/compute.cc`、`scripts/analysis.py`（提交 `8328ecfdfa7246aa874b92fd6a6c247633d0f283`）。
- **通读：** 已完成
- **核对的提交：** `8328ecfdfa7246aa874b92fd6a6c247633d0f283`
- **README：** https://github.com/CruxDevStuff/allan_ros2/blob/8328ecfdfa7246aa874b92fd6a6c247633d0f283/README.md
- **维护方短描述：** ROS2 package for analysing IMU noise parameters using allan deviation plots. Based on Kalibr IMU noise model
- **文档段落：** 特性说明、ROS2 构建与配置、运行节点、deviation.csv 输出与 analysis.py 标定拟合
- **核对结论：** 该仓库是一个遵循 BSD-3-Clause 协议的 ROS 2（Foxy/Humble，Jazzy 见单独分支）IMU 噪声分析包，基于 Kalibr IMU 噪声模型计算六轴 Allan 方差并生成标定参数。C++ 节点 `allan_node`（`src/allan_node_main.cc` + `AllanNode`）通过 `rosbag2_cpp::readers::SequentialReader` 离线读取 `sqlite3` 或 `mcap` 格式的 ROS 2 bag，原生支持 `sensor_msgs/Imu`、`px4_msgs/SensorCombined` 与 `px4_msgs/VehicleImuStatus` 三种消息反序列化，并用 OpenMP 并行计算 `1*0.1s` 到 `999*0.1s` 的窗口均值与 Allan 标准差写入 `deviation.csv`。随后由 `scripts/analysis.py` 对 `deviation.csv` 做双对数曲线斜率拟合，绘制加速度计与陀螺仪 Allan 偏差图并输出供 Kalibr 使用的 `imu.yaml`。
- [README.md](https://github.com/CruxDevStuff/allan_ros2/blob/8328ecfdfa7246aa874b92fd6a6c247633d0f283/README.md)
- [src/allan_node.cc](https://github.com/CruxDevStuff/allan_ros2/blob/8328ecfdfa7246aa874b92fd6a6c247633d0f283/src/allan_node.cc)
- [src/compute.cc](https://github.com/CruxDevStuff/allan_ros2/blob/8328ecfdfa7246aa874b92fd6a6c247633d0f283/src/compute.cc)
- [scripts/analysis.py](https://github.com/CruxDevStuff/allan_ros2/blob/8328ecfdfa7246aa874b92fd6a6c247633d0f283/scripts/analysis.py)
