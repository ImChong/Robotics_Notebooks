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
  - ../../sources/repos/lumos_sdk.md
summary: "提供基于 LCM 的状态读写和示例。Python Nix 状态工具接收异步状态并有独立的等候逻辑。"
institutions:
  - lumos
original:
  - ../../sources/repos/lumos_sdk.md
---

# Lumos SDK｜鹿明机器人设备接口

## 一句话定义

提供基于 LCM 的状态读写和示例。Python Nix 状态工具接收异步状态并有独立的等候逻辑。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SDK | Software Development Kit | 软件接口和开发示例 |
| API | Application Programming Interface | 主机程序调用接口 |
| LCM | Lightweight Communications and Marshalling | 状态和控制消息总线 |

## 为什么重要

发布期望状态和收到同一状态反馈并不同时发生。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第一层** 分组。

## 核心原理

开发端构建 LCM 客户端并订阅状态，状态消息经解码供命令行观察；等待过程独立判断目标状态及超时。

| 字段 | 内容 |
|------|------|
| 机构 | 鹿明机器人 |
| 类别 | SDK/驱动 |
| 官方组织 | https://github.com/LumosRobot |

## 工程实践

区分设备状态、关节命令和诊断工具，先核对工具采用的消息定义、适配平台和接口版本。

固定 [源码快照](https://github.com/LumosRobot/lumos_sdk/tree/43c2a801876ef40548689abc14d980d081cbde9a) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

未验证状态切换抖动、模型表现或实时保证；公开仓库内容不可自动视为允许复制分发。

许可：固定快照根目录未找到许可，不以公开可见推断再分发许可。 本次仅静态核对。

## 源码运行时序图

入口：`cmake -S . -B build && cmake --build build` 后运行 `./build/nix_joint_cmd --component WAIST --hold-seconds 0.5`（Python 等价入口：`python3 python/nix_debug_state.py enter` 与 `python3 python/nix_joint_cmd.py single ...`）。机器人侧 `lumos_controller` 不在本仓库内，时序图中该参与者的行为仅依据 README 描述。

```mermaid
sequenceDiagram
    participant Ex as example/nix_joint_cmd.cpp main
    participant Mgr as SdkRobotManager (src/sdk_robot_manager.cpp)
    participant Bus as LCM 组播 (lcm_robot_cmd / lcm_joint_cmd 等)
    participant Ctl as 机器人侧 lumos_controller（README 描述，非本仓库）
    Ex->>Mgr: Init()（等待 lcm_.good()，启动 HandleLcmRecv 线程）
    Ex->>Mgr: SetRobotStatusCb / SetImuDataCb / SetJointDataCb
    Mgr->>Bus: subscribe lcm_robot_status / lcm_imu_data / lcm_joint_data
    Bus-->>Ex: IMU 回调累计 g_imu_count（最多等 3 秒，为 0 则退出）
    Ex->>Mgr: SendRobotCmd(RESET)（ensure_reset_briefly）
    Mgr->>Bus: publish lcm_robot_cmd / robot_cmd_lcmt
    Bus->>Ctl: 状态切换请求
    Ctl-->>Ex: lcm_robot_status（wait_state 确认）
    Ex->>Mgr: SendRobotCmd(STAND)
    Mgr->>Bus: publish lcm_robot_cmd
    Ctl-->>Ex: lcm_robot_status = STAND(2)
    Note over Ex: 等待 kStandSettleSec=11 秒让站立插值完成
    Ex->>Mgr: SendRobotCmd(DEBUG)
    Mgr->>Bus: publish lcm_robot_cmd
    Ctl-->>Ex: lcm_robot_status = DEBUG(10)（wait_state 超时则不发关节命令）
    loop 100 Hz（kControlHz）：从当前 pos_high 插值到目标位置
        Ex->>Mgr: SendJointCmds(vector<SdkJointCmd>)
        Mgr->>Bus: publish lcm_joint_cmd / joint_cmds_lcmt
        Bus->>Ctl: 关节目标（仅 DEBUG 状态生效）
        Ctl-->>Ex: lcm_joint_data / joint_datasets_lcmt 更新 g_current_pos
    end
```

图依据：lumos_sdk@43c2a80，读过 README.md、CMakeLists.txt、src/sdk_robot_manager.cpp、example/nix_joint_cmd.cpp（main 流程）、python/nix_debug_state.py、python/nix_robot_state.py、python/nix_joint_cmd.py（函数签名级）。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解指令、状态与执行器接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照 SDK、通信与驱动接入。

## 参考来源

- [lumos_sdk 源码归档](../../sources/repos/lumos_sdk.md)（<https://github.com/LumosRobot/lumos_sdk>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 本轮固定源码、核对范围与边界见上方原始归档。

## 推荐继续阅读

- [鹿明机器人 官方组织](https://github.com/LumosRobot)
