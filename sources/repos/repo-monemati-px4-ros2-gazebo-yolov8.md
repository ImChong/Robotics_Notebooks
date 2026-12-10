# monemati/PX4-ROS2-Gazebo-YOLOv8：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/monemati/PX4-ROS2-Gazebo-YOLOv8
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交下的 `README.md`、`How_to_run.md`、`Dockerfile`、`px4_ros2_gazebo.yml`、`setup_gimbal.py`、`uav_camera_det.py`、`keyboard-mavsdk-test.py`、`KeyPressModule.py` 与 `move_car.py`。
- **通读：** 已完成
- **核对的提交：** `1cdb63380f79ac32a7d110e91aa5b6c3344c5050`
- **README：** https://github.com/monemati/PX4-ROS2-Gazebo-YOLOv8/blob/1cdb63380f79ac32a7d110e91aa5b6c3344c5050/README.md
- **维护方短描述：** Aerial Object Detection using a Drone with PX4 Autopilot and ROS 2. PX4 SITL and Gazebo Garden used for Simulation.
- **文档段落：** 入门指引、部署或推理说明
- **核对结论：** 该仓库提供一个基于 Docker（`osrf/ros:humble-desktop-full`）与 `tmuxinator` 的无人机空中目标检测仿真集成工程，将 PX4 SITL（`x500_depth`）、Gazebo Garden、Micro XRCE-DDS Agent、`ros_gz_bridge`、MAVSDK 键盘遥控与 YOLOv8 实时检测串联到 6 个并排终端窗格中。镜像构建阶段通过 `setup_gimbal.py` 改写 `x500_depth/model.sdf` 为机载相机注入俯仰/偏航双轴云台关节；运行时 `uav_camera_det.py` 订阅 ROS 2 `/camera` 图像话题并用 `YOLO('yolov8m.pt')` 检测行人（类别 0）与车辆（类别 2），同时 `move_car.py` 周期性调用 `/world/default/set_pose` 驱动地面车辆绕圈运动。仓库未包含顶层 `LICENSE` 文件；本次仅完成静态代码与编排配置核对，未构建或运行 Docker 仿真容器。
- [Dockerfile](https://github.com/monemati/PX4-ROS2-Gazebo-YOLOv8/blob/1cdb63380f79ac32a7d110e91aa5b6c3344c5050/Dockerfile)
- [px4_ros2_gazebo.yml](https://github.com/monemati/PX4-ROS2-Gazebo-YOLOv8/blob/1cdb63380f79ac32a7d110e91aa5b6c3344c5050/px4_ros2_gazebo.yml)
- [setup_gimbal.py](https://github.com/monemati/PX4-ROS2-Gazebo-YOLOv8/blob/1cdb63380f79ac32a7d110e91aa5b6c3344c5050/setup_gimbal.py)
- [uav_camera_det.py](https://github.com/monemati/PX4-ROS2-Gazebo-YOLOv8/blob/1cdb63380f79ac32a7d110e91aa5b6c3344c5050/uav_camera_det.py)
