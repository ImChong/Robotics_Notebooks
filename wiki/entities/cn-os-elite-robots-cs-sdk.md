---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
project_id: cn-os-elite-robots-cs-sdk
code: https://github.com/Elite-Robots/Elite_Robots_CS_SDK
original:
  - ../../sources/repos/elite_robots_cs_sdk.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/elite_robots_cs_sdk.md
summary: "为艾利特 CS 机械臂提供 C++ 控制接口，外部控制脚本反连主机接收指令，RTSI 侧用于读取状态。"
institutions:
  - elite-robot
---

# Elite_Robots_CS_SDK：艾利特 CS 系列 C++ 通信与控制 SDK

## 一句话定义

**[Elite_Robots_CS_SDK](https://github.com/Elite-Robots/Elite_Robots_CS_SDK/tree/75bb7ea5d224ad3f4ada1c5f9012dc958020aad7)**：为艾利特 CS 机械臂提供 C++ 控制接口，外部控制脚本反连主机接收指令，RTSI 侧用于读取状态。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

servoj 例程把 RTSI 反馈用于初始化与终止判断，后续关节目标经 EliteDriver 的 reverse_server 写入。可从 [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 查其在公司工具链中的位置。

## 核心原理

servoj 例程把 RTSI 反馈用于初始化与终止判断，后续关节目标经 EliteDriver 的 reverse_server 写入。主机与控制器侧脚本的连接方向，和读取 RTSI 状态的客户端路径不同。

```mermaid
flowchart LR
    I["C++ 关节目标"] --> P["外部控制发送"] --> O["机器人动作"]
```

## 工程实践

代码设置 4 ms 目标周期并按 sleep_until 等待；表述为示例的目标时序，而不是已测端到端时延或每个周期必达。非 headless 分支提示在机器人端启动外部控制任务。

## 局限与风险

例程会请求上电、释放刹车并更改关节目标，不是硬件无关的连通性检查；协议正常也不等于轨迹或碰撞安全得到验证。

这里是固定源码的阅读核对，未运行代码或连接机器人。固定提交根 LICENSE 为 MIT。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant A as servoj_example
    participant B as EliteDriver 与 reverse_server
    participant C as 控制器外部控制脚本
    A->>B: 读取 RTSI 实际关节位置
    A->>B: 等待外部控制脚本反连
    A->>B: writeServoj 发送关节目标
    B->>C: 经反连流发送 SERVOJ
    A->>B: 例程结束 stopControl
    C->>C: 按模式接收并执行
```

图依据：[固定提交 75bb7ea5](https://github.com/Elite-Robots/Elite_Robots_CS_SDK/tree/75bb7ea5d224ad3f4ada1c5f9012dc958020aad7)。完整 README、根 LICENSE、servoj_example.cpp、EliteDriver、ReverseInterface、RTSI／Primary 相关实现以及外部控制脚本的对应分支。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解指令、状态与执行器接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照通信、驱动与运行接口。

## 源码运行时序图

入口：`./servoj_example --robot-ip=<ip> --use-headless-mode=true`（`example/servoj_example.cpp`，由 `example/CMakeLists.txt` 构建；库本身无独立可执行入口）

```mermaid
sequenceDiagram
    participant M as servoj_example.cpp main()
    participant D as ELITE::EliteDriver (source/Elite/EliteDriver.cpp)
    participant P as PrimaryPortInterface (source/Primary)
    participant S as TcpServer 侧接口 ReverseInterface / TrajectoryInterface / ScriptCommandInterface
    participant RT as RtsiIOInterface (source/Rtsi)
    participant R as 艾利特 CS 控制器
    participant X as external_control.script (在机器人端运行)

    M->>D: EliteDriver(config) -> init()
    D->>P: connect(robot_ip, PRIMARY_PORT)，取 getLocalIP()
    D->>D: readScriptFile + scriptParamWrite（替换 IP/端口/servoj 参数占位符）
    D->>S: 创建 reverse / trajectory / script_command 三个 TCP 服务端
    alt headless_mode
        D->>P: sendExternalControlScript() -> sendScript(externalControl 脚本)
        P->>R: 经 primary 端口发送脚本
    else 非 headless
        D->>S: 创建 ScriptSender（等待机器人侧 External Control 插件取脚本）
    end
    M->>RT: RtsiIOInterface(output/input recipe).connect(robot_ip)
    M->>P: powerOn() / brakeRelease()
    R->>X: 运行脚本
    X->>S: socket_open 连接 reverse/trajectory/script_command 端口
    M->>D: isRobotConnected() 轮询直到为真
    loop 每 4ms，直到正反向转到 ±3 rad
        M->>RT: getActualJointPositions()
        M->>D: writeServoj(target_joint, 100, false)
        D->>S: ReverseInterface::writeJointCommand(MODE_SERVOJ)
        S->>X: reverse_socket 发送整数编码的关节目标
        X->>R: servoj(joints, t=SERVOJ_TIME, ...)
    end
    M->>D: stopControl()
```

图依据：Elite-Robots/Elite_Robots_CS_SDK@75bb7ea，读过 `example/servoj_example.cpp`、`source/Elite/EliteDriver.cpp`（init、writeServoj、sendExternalControlScript）、`source/resources/external_control.script`（socket_open、servoj 相关行）。`ReverseInterface.cpp`、`RtsiClient.cpp`、`PrimaryPortInterface.cpp` 内部实现未逐行读，相应消息按 EliteDriver.cpp 的调用关系画出。

## 参考来源

- [Elite_Robots_CS_SDK 源码归档](../../sources/repos/elite_robots_cs_sdk.md)（<https://github.com/Elite-Robots/Elite_Robots_CS_SDK>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- [官方固定提交 75bb7ea5](https://github.com/Elite-Robots/Elite_Robots_CS_SDK/tree/75bb7ea5d224ad3f4ada1c5f9012dc958020aad7)

## 推荐继续阅读

- [艾利特机器人 官方组织](https://github.com/Elite-Robots)
