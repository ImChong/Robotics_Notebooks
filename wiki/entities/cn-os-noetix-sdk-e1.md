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
  - ../../sources/repos/noetix_sdk_e1.md
summary: "提供 E1 人形机器人的高层与低层控制头文件、平台库和接口示例。"
institutions:
  - noetix
original:
  - ../../sources/repos/noetix_sdk_e1.md
---

# Noetix E1 SDK｜松延动力 E1 开发接口

## 一句话定义

提供 E1 人形机器人的高层与低层控制头文件、平台库和接口示例。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SDK | Software Development Kit | 厂商接口与例程 |
| DDS | Data Distribution Service | 设备数据分发接口 |
| ABI | Application Binary Interface | 调用预编译库的二进制契约 |

## 为什么重要

调用控制接口与改变上层步态状态不是同一个契约。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第一层** 分组。

## 核心原理

低层例程围绕 LowController 接口读取状态、组织命令；执行细节由预编译库和机器人控制器完成。 LowController 的公开签名以 24 项 MotorCmd 数组下发关节命令，硬件状态与手部状态通过各自回调接口订阅。

| 字段 | 内容 |
|------|------|
| 机构 | 松延动力 |
| 类别 | SDK/驱动 |
| 官方组织 | https://github.com/Noetix-Robotics |

## 工程实践

分清高层、低层接口及平台库版本；状态读取与命令反馈应各自确认。

固定 [源码快照](https://github.com/Noetix-Robotics/noetix_sdk_e1/tree/3055bdc644f61caf948d935ee274c5c48703c24f) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

源码中可核查的头文件和例程不等于开放所有控制器实现，也没有实机认证或性能测量。

许可：根目录 BSD 3-Clause；未审计预编译库。 本次仅静态核对。

## 源码运行时序图

入口：`./build.sh` 后在仓库根目录运行 `build/example_low`（ONNX 策略走路，读 `policy/policy_walk.onnx`）或 `build/example_high`（高层指令）；另有 pybind 模块 `highcontrol_py` / `lowcontrol_py` 与 `examples/py/test_*.py`。SDK 本体是预编译静态库 `lib/<arch>/libnoetix_e1_sdk.a`（DDS 通信在库内，仓库只有头文件），库内部不可读，下图只画示例源码可见的调用。

```mermaid
sequenceDiagram
    participant M as examples/cpp/example_low.cpp main
    participant LC as LowController (lowcontroller.h，libnoetix_e1_sdk.a)
    participant HW as 机器人 DDS 话题 (config/dds.xml)
    participant ORT as onnxruntime 会话 policy_walk.onnx
    participant H as examples/cpp/example_high.cpp
    participant HC as HighController (highcontroller.h)
    M->>M: setenv CYCLONEDDS_URI=config/dds.xml
    M->>LC: LowController::Instance()->init()
    M->>LC: init() 中 subscribe_robot_hardware_status(回调存 latest_hw_status)
    M->>ORT: loadModel(policy_walk.onnx)
    HW-->>M: 回调更新 motor_data / imu_data / remote_data
    loop 每 2ms 的 process()
        M->>M: remote_data 摇杆与按键切换 WorkMode (DEFAULT/LIE/STAND/USERMODE)
        alt USERMODE
            M->>M: updateStateEstimation 读关节与 IMU
            M->>ORT: 每 decimation 步 computeObservation 后 computeActions
            M->>M: 动作按 clipActions 裁剪，换算目标关节位置
            M->>LC: set_joint(array of 24 MotorCmd)
            LC->>HW: DDS 发送关节指令
        else STAND/LIE/DEFAULT
            M->>M: handleStandMode/handleLieMode/handleDefautMode
        end
    end
    H->>HC: Instance()->init()，subscribe_robot_hardware_status 读手柄
    loop 每 2ms
        H->>HC: publish_cmd(x, yaw, ControlCmd, fileindex)
    end
```

图依据：Noetix-Robotics/noetix_sdk_e1@3055bdc，读过 README.md、CMakeLists.txt（仅 add_executable/依赖 grep）、include/{lowcontroller,highcontroller}.h、include/common.h（ControlCmd 枚举）、examples/cpp/example_low.cpp（main、init、handleUserMode 开头与末尾、process 开头）、examples/cpp/example_high.cpp、examples/py/test_low.py；libnoetix_e1_sdk.a 内部为二进制未读；STAND/LIE/DEFAULT 分支内是否调用 set_joint 未逐行核对，故图中只写函数名；pybind 与 test_high.py 未读。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解指令、状态与执行器接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照 SDK、通信与驱动接入。

## 参考来源

- [noetix_sdk_e1 源码归档](../../sources/repos/noetix_sdk_e1.md)（<https://github.com/Noetix-Robotics/noetix_sdk_e1>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 本轮固定源码、核对范围与边界见上方原始归档。

## 推荐继续阅读

- [松延动力 官方组织](https://github.com/Noetix-Robotics)
