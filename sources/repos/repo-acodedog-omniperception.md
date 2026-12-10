# aCodeDog/OmniPerception：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/aCodeDog/OmniPerception
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交下的仓库目录结构、`README.md`、`LidarSensor/README.md`、`LidarSensor/OPTIMIZATION_SUMMARY.md`、`LidarSensor/setup.py`、`LidarSensor/LidarSensor/lidar_sensor.py`、`LidarSensor/LidarSensor/isaacgym_camera_sensor.py`、`LidarSensor/LidarSensor/example/isaacgym/unitree_g1.py`、`LidarSensor/LidarSensor/sensor_pattern/sensor_lidar/lidar_vis_ros2.py` 与 `Train/reference/observations.py`。
- **通读：** 已完成
- **核对的提交：** `a1059ae3ffb91ebea2854f8633a28027a0477d1c`
- **README：** https://github.com/aCodeDog/OmniPerception/blob/a1059ae3ffb91ebea2854f8633a28027a0477d1c/README.md
- **核对结论：** 该仓库围绕 CoRL 2025 论文《Omni-Perception》提供 GPU 加速的激光雷达仿真传感器模块 `LidarSensor`，主 README 标明强化学习训练代码与部署代码仍处于开发或规划中。`LidarSensor` 基于 NVIDIA Warp 与 Taichi 光线求交内核实现，支持 Simple Grid、Livox（Mid-360、Avia 等 `.npy` 扫描模式）及传统旋转式（HDL-64、VLP-32、OS-128）雷达模式，并附带 IsaacGym、Genesis、IsaacLab 与 MuJoCo+ROS2 示例；`LidarSensor/setup.py` 声明 BSD-3-Clause 协议且要求 Python >= 3.8（顶层徽章注明 MIT 与 CUDA 11.0+）。本次仅完成静态源码与配置核对，未实际安装依赖、编译内核或运行仿真与训练验证。
- [LidarSensor/LidarSensor/lidar_sensor.py](https://github.com/aCodeDog/OmniPerception/blob/a1059ae3ffb91ebea2854f8633a28027a0477d1c/LidarSensor/LidarSensor/lidar_sensor.py)
- [LidarSensor/LidarSensor/example/isaacgym/unitree_g1.py](https://github.com/aCodeDog/OmniPerception/blob/a1059ae3ffb91ebea2854f8633a28027a0477d1c/LidarSensor/LidarSensor/example/isaacgym/unitree_g1.py)
- [LidarSensor/LidarSensor/sensor_pattern/sensor_lidar/lidar_vis_ros2.py](https://github.com/aCodeDog/OmniPerception/blob/a1059ae3ffb91ebea2854f8633a28027a0477d1c/LidarSensor/LidarSensor/sensor_pattern/sensor_lidar/lidar_vis_ros2.py)
- [Train/reference/observations.py](https://github.com/aCodeDog/OmniPerception/blob/a1059ae3ffb91ebea2854f8633a28027a0477d1c/Train/reference/observations.py)
