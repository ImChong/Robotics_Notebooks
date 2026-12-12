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
  - ../../sources/repos/rm_api2.md
summary: "以多语言封装和预编译 C 库接入睿尔曼机械臂，提供创建连接、状态查询和运动 API。"
institutions:
  - realman
original:
  - ../../sources/repos/rm_api2.md
---

# RealMan RM API 2｜睿尔曼机械臂开发接口

## 一句话定义

以多语言封装和预编译 C 库接入睿尔曼机械臂，提供创建连接、状态查询和运动 API。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| API | Application Programming Interface | 上位机调用接口 |
| DLL | Dynamic-Link Library | Windows 动态库 |
| ABI | Application Binary Interface | 绑定层与预编译库的二进制接口 |

## 为什么重要

成功取得连接句柄、单条 API 返回零和完整轨迹验收是三件事。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第五层** 分组。

## 核心原理

Python 示例先初始化线程模式、创建句柄并读取型号和版本，再按型号选取示教点，经 ctypes 路径调用预编译接口。

| 字段 | 内容 |
|------|------|
| 机构 | 睿尔曼智能 |
| 类别 | SDK/驱动 |
| 官方组织 | https://github.com/RealManRobot |

## 工程实践

先检查句柄和设备型号；阻塞参数控制客户端何时返回，不能替代对独立状态和外部安全限制的检查。

固定 [源码快照](https://github.com/RealManRobot/RM_API2/tree/a810b9fdea29e3567c5e9155794e6ef9cc17be62) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

本次仅核对示例和 Python 包装；厂商二进制内部、控制器协议及跨机型实时性没有验证。

许可：固定快照的根目录未见许可证；公开示例和预编译库不等于已授予再分发权。 本次仅静态核对。

## 源码运行时序图

入口：`python ./src/main.py`（在 `Demo/RMDemo_Python/RMDemo_SimpleProcess` 目录下；`main()` 位于 `src/core/demo_simple_process.py`）。本仓库是预编译库（`libapi_c.so` / `api_c.dll`）加头文件与多语言 Demo，库内部实现与线协议不在仓库源码中，图只画到库边界。

```mermaid
sequenceDiagram
    participant M as src/main.py
    participant D as demo_simple_process.main()<br/>RobotArmController
    participant R as Robotic_Arm.rm_robot_interface.RoboticArm
    participant W as rm_ctypes_wrap(ctypes)
    participant L as libapi_c.so(预编译，闭源)
    participant C as 机械臂控制器(192.168.1.18:8080)
    M->>D: main()
    D->>R: RoboticArm(rm_thread_mode_e(2))
    R->>W: rm_init(mode) 并打印 rm_api_version()
    D->>R: rm_create_robot_arm("192.168.1.18", 8080, 3)
    R->>W: rm_set_log_call_back / rm_create_robot_arm / rm_get_robot_info
    W->>L: 调用 C 接口(ctypes cdecl)
    L-->>C: 建立连接(库内部实现未读)
    R-->>D: handle(id==-1 则退出)
    D->>R: rm_get_arm_software_info()
    D->>R: rm_get_robot_info() 取 arm_model
    Note over D: 按 arm_model 从 arm_models_to_points 取示教点
    D->>R: rm_movej(joint, v=20, block=1)
    D->>R: rm_movej_p(points[1]) 、 rm_movel(points[2]) 、 rm_movej_p(points[3])
    D->>R: rm_movec(points[4], points[5], loop=2)
    R->>W: rm_movej / rm_movej_p / rm_movel / rm_movec
    W->>L: 运动指令(block=1 阻塞到返回码)
    L-->>D: 返回码 0 成功，非 0 打印错误码
    D->>R: rm_delete_robot_arm()
```

图依据：RealManRobot/RM_API2@a810b9f，读过 README.md、Python/Robotic_Arm/rm_robot_interface.py（RoboticArm、rm_create_robot_arm、rm_delete_robot_arm、rm_movej 等）、rm_ctypes_wrap.py（库加载部分）、Demo/RMDemo_Python/RMDemo_SimpleProcess/readme.md、src/main.py、src/core/demo_simple_process.py；libapi_c.so 内部未读。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解指令、状态与执行器接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照 SDK、通信与驱动接入。

## 参考来源

- [RM_API2 源码归档](../../sources/repos/rm_api2.md)（<https://github.com/RealManRobot/RM_API2>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 本轮固定源码、核对范围与边界见上方原始归档。

## 推荐继续阅读

- [睿尔曼智能 官方组织](https://github.com/RealManRobot)
