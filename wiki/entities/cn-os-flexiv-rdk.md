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
  - ../../sources/repos/flexiv_rdk.md
original:
  - ../../sources/repos/flexiv_rdk.md
summary: "非夕科技 开源项目 flexiv_rdk（SDK/驱动）：提供非夕机器人C++与Python开发接口，使控制、状态、力控和应用程序接入真实机器人。…"
institutions:
  - flexiv
---

# Flexiv RDK｜非夕机械臂开发接口

## 一句话定义

示例先连接机械臂、进入可运行状态，再切换到原语执行模式，通过 `ExecutePrimitive` 提交受支持的任务；`reachedTarget` 用于判断示例等待是否结束。

## 英文缩写速查

SDK（Software Development Kit）：软件开发工具包。

## 为什么重要

在把硬件引入系统之前，先用厂商示例区分设备端、接口端和应用端的问题。

## 核心原理

固定版本下的接口行为应与输入、输出及实际验证范围一起阅读。

## 工程实践

先查设备标识、使能状态、模式切换和原语返回状态；区分收到命令、到达目标和完成工艺三种条件。照示例转换姿态时核对单位、参考坐标系与姿态约定。

## 局限与风险

不能从客户端示例推断机器人内部伺服、安全认证或应用任务的实时保证。 本次为源码静态核对，未运行仿真或连接实机。

## 源码运行时序图

入口（需先按官方 First Time Setup 完成准备，连接的是真实或已配置的 Flexiv 机器人）：`python3 example_py/basics3_primitive_execution.py Enlight-L-123456`

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户 终端
    participant E as basics3_primitive_execution.py main
    participant R as flexivrdk.Robot Python 封装
    participant C as 机器人控制器 闭源库经网络
    participant T as utility.py 工具函数
    U->>E: python3 basics3_primitive_execution.py robot_sn
    E->>R: flexivrdk.Robot(robot_sn) 按序列号连接
    E->>R: fault() 若有故障则 ClearFault()
    E->>R: ServoOn() 使能伺服
    loop 直到 operational() 为真
        E->>R: operational()
    end
    E->>R: info().single_arm_groups 获取单臂关节组
    E->>R: Home() 回到 home 位姿
    E->>R: SwitchMode(NRT_PRIMITIVE_EXECUTION)
    E->>R: ExecutePrimitive 对各关节组下发 MoveJ (target 与 waypoints)
    R->>C: 下发 MoveJ 基元
    loop 直到各组 reachedTarget 为真
        E->>R: primitive_states()
        E->>T: primitive_state_true_for_groups(states, "reachedTarget")
    end
    E->>R: ExecutePrimitive 对各关节组下发 MoveL (世界系目标位姿与 waypoints)
    R->>C: 下发 MoveL 基元
    loop 直到 reachedTarget 为真
        E->>R: primitive_states()
    end
    E->>T: quat2eulerZYX(target_quat, degree=True)
    E->>R: ExecutePrimitive 下发 MoveL (TRAJ START 参考系, 仅旋转)
    R->>C: 下发 MoveL 基元
    loop 直到 reachedTarget 为真
        E->>R: primitive_states()
    end
    E->>R: Stop() 停止并回到 IDLE
```

图依据：flexivrobotics/flexiv_rdk@159d41f，README.md、example_py/basics3_primitive_execution.py、example_py/utility.py、example_py/basics2_clear_fault.py（检索）。库内部（lib/ 下预编译静态库）为闭源，图中 `Robot` 与控制器之间的调用未展开，未运行代码。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人控制系统架构](../methods/robot-control-architecture.md)：对照相关方法与适用场景。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照相关方法与适用场景。

## 参考来源

- [flexiv_rdk 源码归档](../../sources/repos/flexiv_rdk.md)（<https://github.com/flexivrobotics/flexiv_rdk>）

- 源码核对（2026-11-02）：flexivrobotics/flexiv_rdk@159d41f，读过 README.md、example_py/basics3_primitive_execution.py、example_py/utility.py，检索过 example_py/basics2_clear_fault.py；时序图依据以上文件，未运行代码。

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [非夕科技 官方组织](https://github.com/flexivrobotics)
