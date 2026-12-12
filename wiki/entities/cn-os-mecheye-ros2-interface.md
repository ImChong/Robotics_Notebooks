---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/mecheye_ros2_interface.md
original:
  - ../../sources/repos/mecheye_ros2_interface.md
summary: "梅卡曼德 开源项目 mecheye_ros2_interface（工程与工具）：为Mech-Eye工业3D相机提供ROS2接口，使机器人系统能够获取图像、深度和点云并接入感知与操作流程。…"
institutions:
  - mech-mind
---

# Mech-Eye ROS 2 Interface｜梅卡曼德相机服务接口

## 一句话定义

ROS 2 封装从启动参数取得相机信息，经厂商 API 采集后对外提供服务及 ROS 图像/点云。扫描采集不是持续高频的视频流。

## 英文缩写速查

SDK（Software Development Kit）：软件开发工具包。

## 为什么重要

在把硬件引入系统之前，先用厂商示例区分设备端、接口端和应用端的问题。

## 核心原理

固定版本下的接口行为应与输入、输出及实际验证范围一起阅读。

## 工程实践

按 `launch/start_camera.py` 的命名空间连接，先核对连接状态和响应里的 `error_code`，再查话题消息及其坐标系。源码里某些回调记录失败码后仍进入发布分支，不能以看到消息为成功。

## 局限与风险

未启用实机验证；ROS 话题与回调本身不能证明深度、外参或同步精度。 本次为源码静态核对，未运行仿真或连接实机。

## 源码运行时序图

入口：`colcon build` 后 `ros2 run mecheye_ros_interface start`，或 `ros2 launch ~/colcon_ws/src/mecheye_ros2_interface/launch/start_camera.py`；另开终端 `ros2 service call /capture_point_cloud mecheye_ros_interface/srv/CapturePointCloud`。依赖闭源的 Mech-Eye SDK（`mmind::eye`，不在本仓库内）。

```mermaid
sequenceDiagram
    participant L as launch/start_camera.py
    participant Main as src/main.cpp main()
    participant Node as MechMindCamera (src/MechMindCamera.cpp)
    participant SDK as mmind::eye::Camera（Mech-Eye SDK，闭源）
    participant Cli as ros2 service call（用户终端）
    participant Sub as 订阅方 / RViz
    L->>Main: Node(package=mecheye_ros_interface, executable=start, parameters=save_file/camera_ip/fx/fy/u/v)
    L->>L: 另起两个 tf2_ros static_transform_publisher（map → point_cloud 坐标系）
    Main->>Node: rclcpp::init；构造 MechMindCamera
    Node->>Node: declare_parameter/get_parameter；创建 /mechmind/* 七个 publisher
    Node->>SDK: findAndConnect(camera)（失败则抛 Camera not found.）
    Node->>SDK: getCameraInfo；getCameraIntrinsics（或使用 fx/fy/u/v）；setPointCloudUnit(Meter)
    Node->>Node: create_service 注册 capture_* / 用户集 / 各类参数读写服务
    Main->>Main: MultiThreadedExecutor.add_node(node) → spin()
    Cli->>Node: capture_point_cloud 请求
    Node->>SDK: capture3D(Frame3D)
    SDK-->>Node: frame.getUntexturedPointCloud()
    Node->>Node: publishPointCloud(pointCloud)
    Node-->>Sub: /mechmind/point_cloud (PointCloud2)
    Node->>Node: save_file 为 true 时 saveUntexturedPointCloud(PLY, /tmp/point_cloud.ply)
    Node-->>Cli: Response(error_code, error_description)
```

图依据：mecheye_ros2_interface@0123b8b，读过 README.md、src/main.cpp、src/MechMindCamera.cpp（构造函数、capture_depth_map_callback、capture_point_cloud_callback，其余回调仅看注册名）、launch/start_camera.py。其余 capture_* 与参数读写回调内部未读。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人软件系统集成](../methods/robot-software-integration.md)：对照通信、驱动与运行接口。
- [机器人视觉感知](../methods/robot-visual-perception.md)：了解视觉观测与机器人接口。

## 参考来源

- [mecheye_ros2_interface 源码归档](../../sources/repos/mecheye_ros2_interface.md)（<https://github.com/MechMindRobotics/mecheye_ros2_interface>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 源码核对（2026-11-02）：MechMindRobotics/mecheye_ros2_interface@0123b8b，读过 README.md、src/main.cpp、src/MechMindCamera.cpp（构造函数与 capture_depth_map / capture_point_cloud 回调）、launch/start_camera.py；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [梅卡曼德 官方组织](https://github.com/MechMindRobotics)
