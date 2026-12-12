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
  - ../../sources/repos/flexiv_ros2.md
summary: "非夕 RDK 的 ROS 2 集成层，把硬件插件、状态发布和轨迹控制放在同一个启动配置中。"
institutions:
  - flexiv
original:
  - ../../sources/repos/flexiv_ros2.md
---

# Flexiv ROS 2 integration｜非夕机械臂 ROS 2 集成

## 一句话定义

非夕 RDK 的 ROS 2 集成层，把硬件插件、状态发布和轨迹控制放在同一个启动配置中。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RDK | Robotic Development Kit | 厂商机械臂接口 |
| ROS | Robot Operating System | 软件中间件 |
| URDF | Unified Robot Description Format | 机器人描述 |

## 为什么重要

规划端不应直接假设每次 RDK 调用都是 ROS 轨迹指令。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第五层** 分组。

## 核心原理

启动文件生成机器人描述并启动控制器管理器；硬件插件通过 RDK 读取状态，按配置选择关节位置或关节力矩的流式命令。

| 字段 | 内容 |
|------|------|
| 机构 | 非夕科技 |
| 类别 | 工程与工具 |
| 官方组织 | https://github.com/flexivrobotics |

## 工程实践

核对机型、控制模式和是否使用假硬件；状态接口、控制接口和夹爪加载须与控制器配置匹配。

固定 [源码快照](https://github.com/flexivrobotics/flexiv_ros2/tree/a165e88a2b41cb7e09b46aa1bfb842718ee783b1) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

假硬件可验证节点和接口接线，不验证实机动力学、控制器固件或实时性。

许可：根目录 Apache-2.0，外部 RDK 按另行说明。 本次仅静态核对。

## 源码运行时序图

入口：`ros2 launch flexiv_bringup flexiv.launch.py robot_sn:=Enlight-L-123456 robot_type:=Enlight-L`（使用 `use_fake_hardware:=true` 时改由 FakeSystem 替代真机硬件）

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户 终端
    participant LF as flexiv_bringup flexiv.launch.py
    participant CM as controller_manager ros2_control_node
    participant HW as flexiv_hardware FlexivHardwareInterface
    participant RDK as flexiv::rdk::Robot 闭源库经网络连接控制器
    participant JS as joint_state_broadcaster
    participant RS as flexiv_robot_states_broadcaster
    participant GR as flexiv_gripper 节点 仅 load_gripper
    participant AC as flexiv_arm_controller JointTrajectoryController
    U->>LF: ros2 launch flexiv_bringup flexiv.launch.py robot_sn robot_type
    LF->>LF: xacro flexiv.urdf.xacro 生成 robot_description (ros2_control:=true)
    LF->>CM: 启动 ros2_control_node, 加载 flexiv_controllers.yaml 与 robot_sn, rdk_control_mode
    CM->>HW: 加载插件 flexiv_hardware/FlexivHardwareInterface
    HW->>RDK: on_init: make_unique Robot(robot_sn)
    LF->>JS: spawner 启动 joint_state_broadcaster
    JS->>CM: 注册并激活关节状态广播
    LF->>RS: spawner 启动 flexiv_robot_states_broadcaster
    alt load_gripper=true
        LF->>GR: OnProcessExit 后启动 flexiv_gripper 节点与 wait_for_gripper_ready
        GR-->>LF: wait_for_gripper_ready 退出码为 0 则继续, 否则关闭系统
    end
    LF->>AC: spawner 启动 flexiv_arm_controller (无夹爪时紧跟 joint_state_broadcaster 退出)
    CM->>HW: on_activate
    HW->>RDK: fault() 若有故障则 ClearFault()
    HW->>RDK: info(), ServoOn(), 循环直到 operational()
    loop 控制循环
        CM->>HW: read()
        HW->>RDK: states(), digital_inputs()
        HW-->>CM: 写入 q, dtheta, tau 等 state interface
        CM->>AC: update() 计算关节命令
        CM->>HW: write()
        alt 模式为 RT_JOINT_POSITION
            HW->>RDK: StreamJointPosition(rt_joint_position_cmds_)
        else 模式为 RT_JOINT_TORQUE
            HW->>RDK: StreamJointTorque(rt_joint_torque_cmds_)
        end
        CM->>RS: update() 发布 flexiv_robot_states 等话题
    end
    CM->>HW: on_deactivate
    HW->>RDK: Stop()
```

图依据：flexivrobotics/flexiv_ros2@a165e88，README.md、flexiv_bringup/launch/flexiv.launch.py、flexiv_bringup/config/flexiv_controllers.yaml（节选）、flexiv_hardware/src/flexiv_hardware_interface.cpp（节选）。RDK 内部闭源，ros2_control 的 read/write 调度为框架行为，未运行代码。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人控制系统架构](../methods/robot-control-architecture.md)：对照相关方法与适用场景。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照相关方法与适用场景。

## 参考来源

- [flexiv_ros2 源码归档](../../sources/repos/flexiv_ros2.md)（<https://github.com/flexivrobotics/flexiv_ros2>）

- 本轮固定源码、核对范围与边界见上方原始归档。

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [非夕科技 官方组织](https://github.com/flexivrobotics)
