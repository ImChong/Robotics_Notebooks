---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
project_id: cn-os-wujihandros2
code: https://github.com/wuji-technology/wujihandros2
original:
  - ../../sources/repos/wujihandros2.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/wujihandros2.md
summary: "Wuji Hand 的 ROS 2 驱动和启动包，发布 20 关节状态、接收关节位置目标，另有诊断及关节使能服务。"
institutions:
  - wuji-robotics
---

# wujihandros2：舞肌灵巧手 ROS 2 驱动

## 一句话定义

**[wujihandros2](https://github.com/wuji-technology/wujihandros2/tree/95000ed979779c5c7edb6b9d5748d5f40b68fb04)**：Wuji Hand 的 ROS 2 驱动和启动包，发布 20 关节状态、接收关节位置目标，另有诊断及关节使能服务。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第三层** 分组。
- 与 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 同源策展；本页为 **独立详情节点**，便于从公司清单跳到机制与入口说明。

## 核心原理

ROS 2 启动层选定设备，驱动连到 wujihandcpp 并建实时控制器；控制命令与状态输出都走 JointState，诊断另有消息和较低频率的读取线程。单手模式按命名空间隔离，URDF 来自独立的 wuji-description 子模块。

## 工程实践

- 先按硬件序列号匹配设备；未传时才按左右手选择，均为空时 SDK 按唯一设备连接。状态名带左右手前缀，命令可按名称匹配或按顺序给位置。
- 发送前核对全部 20 个目标：位置数组先置零，未匹配或未填写的关节不会自动保持目标。状态定时器从控制器缓存读位置和 effort，不能当成每条消息都有新的硬件采样。

## 局限与风险

- 1000 Hz 是默认 ROS 状态定时器，10 Hz 是默认诊断定时器，不是闭环端到端延迟保证。源码导出的 joint limits 是占位常量，诊断 enabled 字段由错误码是否为零填写，均不宜当成硬件实测。
- 首次连接会让驱动使能关节；本页只做静态核对，未接真机或执行启动。

## 源码运行时序图

入口：`ros2 launch wujihand_bringup wujihand.launch.py`（可加 `hand_name:=hand_0`、`serial_number:=<SN>` 或 `hand_side:=left|right`、`rviz:=true`；驱动节点为 `wujihand_driver_node`，入口 `wujihand_driver/src/main.cpp`）。

```mermaid
sequenceDiagram
    autonumber
    participant L as wujihand_bringup/launch/wujihand.launch.py
    participant N as wujihand_driver_node.cpp WujiHandDriverNode
    participant HW as wujihandcpp device/hand.hpp Hand 与 controller
    participant AP as ROS2 上层节点 或 ros2 命令行
    participant H as wujihand_bringup/launch/common.py
    participant RSP as robot_state_publisher

    L->>N: 启动 wujihand_driver_node 传入 serial_number hand_side publish_rate filter_cutoff_freq diagnostics_rate
    N->>N: declare_parameter 并读取参数
    N->>HW: connect_hardware 按 serial_number 或 hand_side 构造 Hand
    N->>HW: realtime_controller true 与 LowPass 滤波器
    N->>HW: write Enabled true 使能关节
    N->>HW: read Handedness 与固件版本
    N->>HW: 读取 ActualPosition 并发送初始目标
    N->>N: 创建 joint_states 与 hand_diagnostics 发布者
    N->>N: 创建 joint_commands 订阅 以及 set_enabled reset_error 服务
    N->>N: 创建 state 定时器 默认 1000 Hz 与 diagnostics 定时器 默认 10 Hz
    L->>H: TimerAction 2 秒后进入 spawn_robot_state_publisher
    H->>N: 查询 handedness 参数
    H->>RSP: 成功时读取对应 URDF 并在相同命名空间启动
    loop state 定时器
        N->>HW: 读 controller 的 actual position 与 effort
        N->>AP: 发布 joint_states
        N->>RSP: 同命名空间 joint_states
    end
    loop diagnostics 定时器
        N->>HW: 若上次已完成则在线程中读温度 电压 错误码 effort 限值
        N->>AP: 发布 hand_diagnostics
    end
    AP->>N: joint_commands 发送 JointState
    N->>N: command_callback 按名字或位置顺序组装 5x4 目标
    N->>HW: controller set_joint_target_position
    AP->>N: set_enabled 服务请求
    N->>HW: write Enabled 作用于全部或指定关节
    N-->>AP: SetEnabled 响应
    Note over N,HW: 节点析构时 disconnect_hardware 失能关节
```

图依据：[wuji-technology/wujihandros2@95000ed9](https://github.com/wuji-technology/wujihandros2/tree/95000ed979779c5c7edb6b9d5748d5f40b68fb04)。完整 README、.gitmodules、三个 package.xml、单手 launch 与 common.py、main.cpp 和驱动连接/状态/诊断/命令入口；不覆盖下游 USB 传输实现或多手测试。 未运行代码。

## 关联页面

- [机器人操作](../tasks/manipulation.md) — 延伸阅读，理解操作任务与工具接口。
- [遥操作](../tasks/teleoperation.md) — 延伸阅读，理解操作员与机器人之间的控制接口。
- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

## 参考来源

- [官方仓库固定提交 `95000ed9`](https://github.com/wuji-technology/wujihandros2/tree/95000ed979779c5c7edb6b9d5748d5f40b68fb04)。README 徽章及 bringup 清单写 MIT，driver 与 msgs 清单写 Apache-2.0；固定树无根 LICENSE，不能以徽章为整仓许可证。
- [wujihandros2 源码归档](../../sources/repos/wujihandros2.md)（<https://github.com/wuji-technology/wujihandros2>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [舞肌科技 官方组织](https://github.com/wuji-technology)
