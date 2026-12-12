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
  - ../../sources/repos/panthera-ht_sdk.md
summary: "高擎 Panthera 机械臂的上位机示例，包含 Python 封装及 C++ 底层实现。"
institutions:
  - hightorque
original:
  - ../../sources/repos/panthera-ht_sdk.md
---

# Panthera HT SDK｜高擎机械臂开发包

## 一句话定义

高擎 Panthera 机械臂的上位机示例，包含 Python 封装及 C++ 底层实现。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SDK | Software Development Kit | 设备开发接口 |
| CAN | Controller Area Network | 底层设备总线 |
| URDF | Unified Robot Description Format | 机器人的描述资产格式 |

## 为什么重要

脚本层关节目标、底层电机接口和连接适配是不同层次。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第一层** 分组。

## 核心原理

关节示例经 Python 包调用绑定的 C++ 对象；本页旧时序以这条入口为范围。 被核对的脚本在动作前请求刷新电机状态，使用弧度位置，按 duration 设定 moveJ。示例调用阻塞选项不意味着实际所有关节严格同步到达。

| 字段 | 内容 |
|------|------|
| 机构 | 高擎机电 |
| 类别 | SDK/驱动 |
| 官方组织 | https://github.com/HighTorque-Robotics |

## 工程实践

先核对目标型号与单位、串行驱动和实际电机映射，不从示例参数推断通用默认值。

固定 [源码快照](https://github.com/HighTorque-Robotics/Panthera-HT_SDK/tree/7c506f88155109eccb156287b4a1263f5e8b8ed0) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

未验证全部 C++ 例程，也未上机测量通信时延或控制精度。

许可：根目录 MIT；外部设备固件独立核对。 本次仅静态核对。

## 源码运行时序图

入口：`python scripts/1_moveJ_control.py`（在 `panthera_python/` 下；需先按 README 安装 `hightorque_robot` whl，或用 `panthera_cpp/motor_cpp` + `src/bindings.cpp` 源码编译）。

```mermaid
sequenceDiagram
    participant U as 用户 / scripts/1_moveJ_control.py
    participant P as scripts/Panthera_lib/Panthera.py<br/>class Panthera(htr.Robot)
    participant B as hightorque_robot (pybind11)<br/>src/bindings.cpp
    participant R as motor_cpp/src/hardware/robot.cpp<br/>robot
    participant M as hardware/motor.cpp<br/>motor
    participant CB as canboard.cpp → canport.cpp
    participant SD as serial_driver.cpp
    participant HW as 串口 CAN 板 / 关节电机

    U->>P: Panthera()（默认 robot_param/Follower.yaml）
    P->>P: _load_config_file；_load_joint_limits；_prepare_sdk_config
    P->>B: super().__init__(sdk_config_path)
    B->>R: robot(config_path) → init_robot
    R->>SD: 打开串口，启动 recv_1for6_42 接收线程
    R->>HW: send_get_motor_state_cmd（探测电机）
    P->>P: _init_motors；_load_motor_parameters；_load_urdf_model（pinocchio）
    U->>P: send_get_motor_state_cmd；motor_send_cmd（sleep 0.5 s ×2）
    P->>R: robot::send_get_motor_state_cmd / motor_send_cmd
    R->>CB: canboard → canport
    CB->>SD: send_2(&cdc_tr_message)
    SD->>HW: 串口写出
    HW-->>SD: 电机状态帧 → recv 线程更新 motor 状态

    U->>P: moveJ(pos, duration, max_tqu, iswait=True)
    P->>P: 检查关节限位；vel = (pos - get_current_pos()) / duration
    P->>P: Joint_Pos_Vel(pos, vel, max_tqu)
    loop 每个关节 i
        P->>M: Motors[i].pos_vel_MAXtqe(pos, vel, torque_max)
    end
    P->>R: motor_send_cmd()
    R->>CB: canboard::motor_send_cmd → canport::motor_send_cmd
    CB->>SD: send_2 → 串口帧 (MODE_POS_VEL_TQE)
    SD->>HW: 位置 / 速度 / 最大力矩指令
    P->>P: wait_for_position(pos, tolerance, timeout)
    P-->>U: True / False

    U->>P: gripper_close() / gripper_open()
    Note over P,M: 脚本中依次 moveJ(zero→pos1→pos2→pos1→zero)，并穿插夹爪开合
    Note over U,R: C++ 路径对应 panthera_cpp/robot_cpp（Panthera.cpp + example/*.cpp），<br/>与 motor_cpp 同属 hightorque_robot 库；本图未逐行核对 C++ 例程
```

图依据：HighTorque-Robotics/Panthera-HT_SDK@7c506f8，读过 README.md、panthera_python/README.md、panthera_python/scripts/1_moveJ_control.py、scripts/Panthera_lib/Panthera.py（__init__、moveJ、Joint_Pos_Vel）、panthera_python/src/bindings.cpp（include 与类注册）、panthera_cpp/motor_cpp/src/hardware/{robot,motor,canboard,canport}.cpp 与 src/serial_driver.cpp（相关函数段）。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解指令、状态与执行器接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照 SDK、通信与驱动接入。

## 参考来源

- [Panthera-HT_SDK 源码归档](../../sources/repos/panthera-ht_sdk.md)（<https://github.com/HighTorque-Robotics/Panthera-HT_SDK>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 本轮固定源码、核对范围与边界见上方原始归档。

## 推荐继续阅读

- [高擎机电 官方组织](https://github.com/HighTorque-Robotics)
