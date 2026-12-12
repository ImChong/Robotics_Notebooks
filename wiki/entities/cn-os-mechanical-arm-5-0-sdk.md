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
  - ../../sources/repos/mechanical_arm_5_0_sdk.md
summary: "公开机械臂 5.0 的运行文档、C++ 和 Python 示例，主机侧示例通过本体接口读写。"
institutions:
  - ti5robot
original:
  - ../../sources/repos/mechanical_arm_5_0_sdk.md
---

# Ti5 Mechanical Arm 5.0 SDK｜天链机械臂 5.0 接口

## 一句话定义

公开机械臂 5.0 的运行文档、C++ 和 Python 示例，主机侧示例通过本体接口读写。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SDK | Software Development Kit | 软件接口和开发示例 |
| API | Application Programming Interface | 主机程序调用接口 |
| ABI | Application Binary Interface | 主机与库调用约定 |

## 为什么重要

目录名中的 SDK 对接口范围有约束，不能据此推断厂商固件可修改。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第一层** 分组。

## 核心原理

原文列出按模块运行的构建与示例；C++ main 使用机械臂接口和交互分支；Python 测试脚本调用绑定接口。

| 字段 | 内容 |
|------|------|
| 机构 | 钛虎机器人 |
| 类别 | SDK/驱动 |
| 官方组织 | https://github.com/ti5robot |

## 工程实践

先对照产品版本、执行目录和通信配置；记录示例运行返回与实际状态，避免将二者混淆。

固定 [源码快照](https://github.com/ti5robot/mechanical_arm_5_0_SDK/tree/750bdd661f67200e1bf343d22c8c37fab84b0fbf) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

只核对公开文档、示例及可见调用，未审计预编译实现、许可赋权和真机轨迹。

许可：固定快照根目录未找到许可，不推断厂商二进制的再分发许可。 本次仅静态核对。

## 源码运行时序图

入口：`sudo ./move_sov`（由 `code/src/gcc.sh` 编译 `code/src/main.cpp` 得到，见 README「SDK运行」）

```mermaid
sequenceDiagram
    participant U as 用户终端
    participant M as main.cpp 的 main()
    participant B as Ti5BASIC.h 声明的函数
    participant V as Ti5MOVE.h 声明的函数
    Note over B,V: 仓库只有头文件与预编译 .so，这两组函数的实现源码未提供
    U->>M: sudo ./move_sov
    M->>B: query_can() 查询 CAN 设备序列号
    alt 没有设备
        M-->>U: 提示未找到 USB 设备并 exit(0)
    else 找到设备
        M->>B: ip_address()
        M->>M: signal(SIGINT, signalHandler)
        M->>B: login() 登录 CAN 设备
        M->>V: mechanical_arm_origin() 回零
        M->>V: brake()
        loop 循环 5 次
            M->>V: move_to_joint() 按 TH.j 关节角运动
            M->>V: mechanical_arm_origin()
            M->>V: move_to_pos() 按 TH.pos 位姿运动，x 依次 150 250 350 450，段间 sleep(3)
            M->>V: mechanical_arm_origin()
        end
        M->>B: logout()
    end
    Note over M: Ctrl+C 触发 signalHandler: brake() → inspect_brake() → logout() → exit
```

图依据：ti5robot/mechanical_arm_5_0_SDK@750bdd6，读过 code/src/main.cpp、code/src/gcc.sh、code/include/Ti5BASIC.h、code/include/Ti5MOVE.h、code/include/tool.h、机械臂使用/SDK运行.md。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解指令、状态与执行器接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照 SDK、通信与驱动接入。

## 参考来源

- [mechanical_arm_5_0_SDK 源码归档](../../sources/repos/mechanical_arm_5_0_sdk.md)（<https://github.com/ti5robot/mechanical_arm_5_0_SDK>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

- 本轮固定源码、核对范围与边界见上方原始归档。

## 推荐继续阅读

- [钛虎机器人 官方组织](https://github.com/ti5robot)
