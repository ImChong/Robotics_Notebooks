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
  - ../../sources/repos/mycobot_ros.md
summary: "为大象机器人多机型提供 ROS 1 描述与控制示例；280 滑块路线订阅目标关节话题并向设备发送命令。"
institutions:
  - elephant-robotics
original:
  - ../../sources/repos/mycobot_ros.md
---

# myCobot ROS 1 integration｜大象机器人 ROS 1 接入

## 一句话定义

为大象机器人多机型提供 ROS 1 描述与控制示例；280 滑块路线订阅目标关节话题并向设备发送命令。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ROS | Robot Operating System | 组织机器人节点与消息 |
| URDF | Unified Robot Description Format | 机器人描述 |
| GUI | Graphical User Interface | 滑块界面 |

## 为什么重要

滑块话题代表用户目标，不是编码器回读。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第五层** 分组。

## 核心原理

ROS launch 拉起描述和可视化节点，脚本订阅 JointState，将弧度转角度并通过 MyCobot280 发送。与 ROS 2 版不同，该脚本构造 SDK 对象使用读取的 baud 参数。

| 字段 | 内容 |
|------|------|
| 机构 | 大象机器人 |
| 类别 | 仿真环境 |
| 官方组织 | https://github.com/elephantrobotics |

## 工程实践

先固定机型、ROS 发行版、串口配置及机器人固件；把 RViz 显示与关节真实反馈分别验收。

固定 [源码快照](https://github.com/elephantrobotics/mycobot_ros/tree/c0d6fbe8f7d9b18b46a9fcb0b041e5bc2d66196b) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

仅核对 280 的一条 ROS 1 示例，不能类推所有包、MoveIt 执行或实机精度。

许可：根许可证正文为 BSD 3-Clause，署名栏仍为占位文本，组件条款另查。 本次仅静态核对。

## 源码运行时序图

入口（两步，取 `mycobot_280` 包的 slider 控制路线）：

- 显示模型与滑条：`roslaunch mycobot_280 slider_control.launch`（docker-compose 默认 `LAUNCH_TARGET` 即此文件）
- 真机控制节点：`rosrun mycobot_280 slider_control.py _port:=/dev/ttyUSB0 _baud:=115200`（launch 中该节点已被注释，需单独启动；CMakeLists 通过 `catkin_install_python` 安装该脚本）

仓库另有 mecharm、Mybuddy、myArm、mycobot_320 等多套包，本图只取 mycobot_280 一条路线。

```mermaid
sequenceDiagram
    participant U as 用户
    participant L as slider_control.launch
    participant RSP as robot_state_publisher
    participant JG as joint_state_publisher_gui
    participant RV as rviz
    participant CS as slider_control.py（control_slider 节点）
    participant MC as MyCobot280（pymycobot）
    U->>L: roslaunch mycobot_280 slider_control.launch
    L->>L: param robot_description 由 xacro 读入 mycobot_280_m5.urdf
    L->>RSP: 启动 robot_state_publisher
    L->>JG: 启动 joint_state_publisher_gui
    L->>RV: 启动 rviz，-d config/mycobot.rviz
    Note over L: control_slider 节点在 launch 中已注释，不随此处启动
    U->>CS: rosrun mycobot_280 slider_control.py 单独启动
    CS->>CS: rospy.init_node("control_slider")，读取 ~port 与 ~baud
    CS->>MC: MyCobot280(port, baud)
    CS->>MC: set_fresh_mode(1)
    CS->>CS: rospy.Subscriber("joint_states", JointState, callback)
    U->>JG: 拖动滑条
    JG-->>CS: joint_states 话题（ROS 约定，非本仓库代码）
    CS->>CS: callback 弧度转角度，保留 2 位小数
    CS->>MC: send_angles(data_list, 25)
```

图依据：elephantrobotics/mycobot_ros@c0d6fbe，读过 README.md、docker-compose.yml、mycobot_280/mycobot_280/launch/slider_control.launch、mycobot_280/mycobot_280/scripts/slider_control.py、mycobot_280/mycobot_280/CMakeLists.txt（install 段）、mycobot_280/mycobot_280/package.xml。pymycobot 库内部未读。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人仿真环境集成](../methods/robot-simulation-integration.md)：了解模型、控制与仿真接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照仿真与软件模块的接口。

## 参考来源

- [mycobot_ros 源码归档](../../sources/repos/mycobot_ros.md)（<https://github.com/elephantrobotics/mycobot_ros>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

- 本轮固定源码、核对范围与边界见上方原始归档。

## 推荐继续阅读

- [大象机器人 官方组织](https://github.com/elephantrobotics)
