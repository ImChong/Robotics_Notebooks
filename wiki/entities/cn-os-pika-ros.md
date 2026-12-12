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
  - ../../sources/repos/pika_ros.md
summary: "将 Pika 采集器的串口状态和鱼眼 USB 成像接入 ROS 1 话题。"
institutions:
  - agilex
original:
  - ../../sources/repos/pika_ros.md
---

# Pika ROS 1 integration｜松灵采集设备 ROS 接入

## 一句话定义

将 Pika 采集器的串口状态和鱼眼 USB 成像接入 ROS 1 话题。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ROS | Robot Operating System | 组织机器人节点与消息 |
| IMU | Inertial Measurement Unit | 串口采集的惯性数据 |
| USB | Universal Serial Bus | 鱼眼画面输入接口 |

## 为什么重要

设备节点分别采样和发布，帧出现不等于传感器已用同一时钟对齐。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第五层** 分组。

## 核心原理

单设备 launch 启动串口处理和 USB 相机节点；相机从 ROS 参数取得设备及尺寸，向图像话题发布，串口帧由 C++ 节点处理。

| 字段 | 内容 |
|------|------|
| 机构 | 松灵机器人 |
| 类别 | 遥操作与数据采集 |
| 官方组织 | https://github.com/agilexrobotics |

## 工程实践

先核对 Noetic 环境、设备映射、话题及时间戳，再校验多模态数据对齐；不要沿用示例中的宽松脚本权限。

固定 [源码快照](https://github.com/agilexrobotics/pika_ros/tree/1ec77880011af608f7f6af8d3c0e7c163b300984) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

不代表 ROS 2 支持、同步精度或可直接训练的示范质量；子模块和设备固件另查。

许可：根目录 BSD 3-Clause，归属文本包含 Tixiao Shan；两个子模块另查。 本次仅静态核对。

## 关联页面

- [模仿学习](../methods/imitation-learning.md) — 延伸阅读，理解示范数据如何用于策略训练。
- [遥操作](../tasks/teleoperation.md) — 延伸阅读，理解操作员与机器人之间的控制接口。
- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

## 源码运行时序图

入口：`bash scripts/start_single_sensor.bash`（脚本内以 `roslaunch sensor_tools open_single_sensor.launch` 启动传感端）。本图只覆盖传感端启动链路；仓库中 `src/data_tools`、`src/data_msgs`、`src/PikaAnyArm` 为未展开的 git 子模块，`pika_locator` 功能包不在仓库内，相关环节不展开。

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户
    participant SH as scripts/start_single_sensor.bash
    participant RL as roslaunch sensor_tools open_single_sensor.launch
    participant GI as serial_gripper_imu（src/sensor_tools/src/serial_gripper_imu.cpp）
    participant CAM as camera_fisheye（src/sensor_tools/scripts/usb_camera.py）
    participant LOC as pika_locator launch（仓库外，未核对）
    participant RS as realsense2_camera rs_camera.launch
    participant ROS as ROS1 话题
    U->>SH: 运行启动脚本
    SH->>SH: sudo 写入 udev 规则，赋予 ttyUSB* / video* 权限
    SH->>RL: serial_port、fisheye_port、camera_fps 等参数
    RL->>GI: 启动节点 serial_gripper_imu（respawn）
    GI->>GI: NodeHandle("~")，读取 serial_port，以 460800 波特率打开串口
    GI->>ROS: advertise /imu/data、/gripper/data、/gripper/joint_state、/joint_state_gripper
    RL->>CAM: 启动节点 camera_fisheye（respawn）
    CAM->>CAM: init_camera：cv2.VideoCapture，按 camera_fps 循环取帧
    CAM->>ROS: 经 remap 发布 /camera_fisheye/color/image_raw 与 camera_info
    RL->>LOC: include pika_single_locator.launch
    RL->>RS: include rs_camera.launch（color/depth 帧率与分辨率同参数）
    RS->>ROS: RealSense 彩色 / 深度话题
```

图依据：agilexrobotics/pika_ros@1ec7788，读过 `README.md`、`scripts/start_single_sensor.bash`、`src/sensor_tools/launch/open_single_sensor.launch`、`src/sensor_tools/src/serial_gripper_imu.cpp`（部分）、`src/sensor_tools/scripts/usb_camera.py`（部分）、`.gitmodules`；未运行代码。

## 参考来源

- [pika_ros 源码归档](../../sources/repos/pika_ros.md)（<https://github.com/agilexrobotics/pika_ros>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 本轮固定源码、核对范围与边界见上方原始归档。

## 推荐继续阅读

- [松灵机器人 官方组织](https://github.com/agilexrobotics)
