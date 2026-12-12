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
  - ../../sources/repos/noetix_sdk_n2.md
summary: "N2 SDK 暴露高层控制与低层设备状态；低层签名使用 18 个 MotorCmd 槽。"
institutions:
  - noetix
original:
  - ../../sources/repos/noetix_sdk_n2.md
---

# Noetix N2 SDK｜松延动力 N2 开发接口

## 一句话定义

N2 SDK 暴露高层控制与低层设备状态；低层签名使用 18 个 MotorCmd 槽。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SDK | Software Development Kit | 软件接口和开发示例 |
| DDS | Data Distribution Service | 设备消息接口 |
| ABI | Application Binary Interface | 预编译库调用约定 |

## 为什么重要

不要把 E1 的 24 项低层关节数组沿用到 N2。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第一层** 分组。

## 核心原理

仓库提供 LowController 关节接口和回调，以及不同入口的高层例程；依赖预编译库驱动设备通信。 对照 lowcontroller.h 的 set_joint 声明与硬件状态回调，不从 E1 或其他模型推断关节枚举。

| 字段 | 内容 |
|------|------|
| 机构 | 松延动力 |
| 类别 | SDK/驱动 |
| 官方组织 | https://github.com/Noetix-Robotics |

## 工程实践

核对型号、平台和控制模式，明确传感器反馈的意义与顺序，再理解示范程序的状态切换。

固定 [源码快照](https://github.com/Noetix-Robotics/noetix_sdk_n2/tree/bdd7268bd6ebb83c824786e31702d4a273936860) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

仅验证接口签名与例程，未审计 DDS 内部实现、芯片固件或实机策略表现。

许可：根目录 BSD 3-Clause，未审计预编译库。 本次仅静态核对。

## 源码运行时序图

入口：`./build.sh` 后在仓库根目录运行 `build/example_low`（ONNX 策略走路，读 `policy/policy_user.onnx`）或 `build/example_high`（高层指令）；另有 pybind 模块 `highcontrol_py` / `lowcontrol_py` 与 `examples/py/test_*.py`（含 `test_policy.py`，未读）。SDK 本体是预编译静态库 `lib/<arch>/libnoetix_n2_sdk.a`（DDS 在库内，仓库只有头文件），库内部不可读，下图只画示例源码可见的调用。

```mermaid
sequenceDiagram
    participant M as examples/cpp/example_low.cpp main
    participant LC as LowController (lowcontroller.h，libnoetix_n2_sdk.a)
    participant HW as 机器人 DDS 话题 (config/dds.xml)
    participant ORT as onnxruntime 会话 policy_user.onnx
    participant H as examples/cpp/example_high.cpp
    participant HC as HighController (highcontroller.h)
    M->>M: setenv CYCLONEDDS_URI=config/dds.xml
    M->>LC: LowController::Instance()->init()
    M->>ORT: loadModel(policy_user.onnx)
    M->>LC: init() 中 subscribe_robot_hardware_status(回调存 latest_hw_status)
    HW-->>M: 回调更新 motor_data / imu_data / remote_data
    loop 每 2ms 的 process()
        M->>M: remote_data 的摇杆与按键切换工作模式
        alt 行走模式 handleWalkMode
            M->>M: updateStateEstimation 读关节与 IMU
            M->>ORT: 每 decimation 步 computeObservation 后 computeActions 执行 Run
            M->>M: 动作按 clipActions 裁剪
            M->>LC: set_joint(array of 18 MotorCmd)
            LC->>HW: DDS 发送关节指令
        else 站立/趴下/默认 handleStandMode/handleLieMode
            M->>LC: set_joint(插值后的 MotorCmd)
        end
    end
    H->>HC: Instance()->init()，subscribe_robot_hardware_status
    loop 主循环
        H->>HC: publish_cmd(x, y, yaw, ControlCmd, fileindex)
    end
```

图依据：Noetix-Robotics/noetix_sdk_n2@bdd7268，读过 README.md、CMakeLists.txt（add_executable/pybind 行）、include/{lowcontroller,highcontroller}.h、examples/cpp/example_low.cpp（main、init 的订阅段、handleWalkMode 开头、process 开头，以及 set_joint 调用位置的 grep）、examples/cpp/example_high.cpp（init/subscribe/publish_cmd 位置）；libnoetix_n2_sdk.a 内部为二进制未读；process 中模式切换细节、handleDefautMode 内行为、pybind 与 test_policy.py 未读。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解指令、状态与执行器接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照 SDK、通信与驱动接入。

## 参考来源

- [noetix_sdk_n2 源码归档](../../sources/repos/noetix_sdk_n2.md)（<https://github.com/Noetix-Robotics/noetix_sdk_n2>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 本轮固定源码、核对范围与边界见上方原始归档。

## 推荐继续阅读

- [松延动力 官方组织](https://github.com/Noetix-Robotics)
