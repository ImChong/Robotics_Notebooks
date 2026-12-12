---
type: entity
tags: [repo, china-embodied-opensource, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/mycobot_ros2.md
summary: "提供 myCobot 机器人描述、可视化及多机型示例；280 滑块示例会把关节状态转成真实硬件命令。"
institutions:
  - elephant-robotics
original:
  - ../../sources/repos/mycobot_ros2.md
---

# myCobot ROS 2 packages｜大象机器人 ROS 2 集成

## 一句话定义

提供 myCobot 机器人描述、可视化及多机型示例；280 滑块示例会把关节状态转成真实硬件命令。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ROS | Robot Operating System | 接入话题与节点 |
| URDF | Unified Robot Description Format | 机器人可视化模型 |
| GUI | Graphical User Interface | 滑块操控界面 |

## 为什么重要

GUI state 是目标输入而非回读，看到 RViz 动作不证明机械臂实际到位。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第五层** 分组。

## 核心原理

启动文件拉起 JointState GUI、robot_state_publisher、RViz 和滑块节点；滑块回调将弧度转为角度传给 MyCobot280。

| 字段 | 内容 |
|------|------|
| 机构 | 大象机器人 |
| 类别 | 仿真环境 |
| 官方组织 | https://github.com/elephantrobotics |

## 工程实践

以机型和固件匹配 ROS 分支；固定示例中节点读取 baud 参数，但 MyCobot280 构造调用写死 115200。

固定 [源码快照](https://github.com/elephantrobotics/mycobot_ros2/tree/d42ff61a78122c79246623391540d75738b03b23) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

此路线不是 MoveIt 执行或闭环测试；不能把其他本体、串口适配或消息单位照搬到 280。

许可：所核对的 280 子包有 BSD 2-Clause；不能推及所有其他包和配套固件。 本次仅静态核对。

## 源码运行时序图

入口：`ros2 launch mycobot_280 slider_control.launch.py`（ROS2 标准命令，取 `mycobot_280` 包 slider 路线；可传 `port:=/dev/ttyUSB0 baud:=115200`）

仓库另有 mecharm、Mybuddy、myArm、mycobot_320 等多套包，本图只取 mycobot_280 一条路线。

```mermaid
sequenceDiagram
    participant U as 用户
    participant LL as slider_control.launch.py
    participant RSP as robot_state_publisher
    participant JG as joint_state_publisher_gui
    participant RV as rviz2
    participant SN as slider_control 节点（Slider_Subscriber）
    participant MC as MyCobot280（pymycobot）
    U->>LL: ros2 launch mycobot_280 slider_control.launch.py
    LL->>LL: robot_description 由 xacro 读取 model 参数指定的 URDF
    LL->>RSP: 启动 robot_state_publisher
    LL->>JG: 启动 joint_state_publisher_gui（gui 参数为 true 时）
    LL->>RV: 启动 rviz2，-d config/mycobot.rviz
    LL->>SN: 启动 slider_control 节点，传入 port 与 baud 参数
    SN->>SN: __init__ 订阅 joint_states（JointState）
    SN->>MC: MyCobot280(port, 115200)，baud 参数已读取但此处写死 115200
    SN->>MC: set_fresh_mode(1)
    U->>JG: 拖动滑条
    JG-->>SN: joint_states 话题（ROS 约定，非本仓库代码）
    SN->>SN: listener_callback 弧度转角度，保留 2 位小数
    SN->>MC: send_angles(data_list, 25)
```

图依据：elephantrobotics/mycobot_ros2@d42ff61，读过 README.md、mycobot_280/mycobot_280/launch/slider_control.launch.py、mycobot_280/mycobot_280/mycobot_280/slider_control.py、mycobot_280/mycobot_280/setup.py（entry_points 段）。pymycobot 库内部未读。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人仿真环境集成](../methods/robot-simulation-integration.md)：了解模型、控制与仿真接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照通信、驱动与运行接口。

## 参考来源

- [mycobot_ros2 源码归档](../../sources/repos/mycobot_ros2.md)（<https://github.com/elephantrobotics/mycobot_ros2>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

- 本轮固定源码、核对范围与边界见上方原始归档。

## 推荐继续阅读

- [大象机器人 官方组织](https://github.com/elephantrobotics)
