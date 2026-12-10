---
type: entity
project_id: plcopen-pyplcopen
tags:
  - plcopen
  - motion-control
  - cpp
  - ethercat
  - ot
status: complete
updated: 2026-12-10
code: https://github.com/lusipad/plcopen
original:
  - ../../sources/repos/plcopen_pyplcopen.md
related:
  - ../concepts/ethercat-protocol.md
  - ../entities/soem.md
  - ../entities/igh-ethercat-master.md
  - ../entities/ruckig.md
  - ../overview/cpp-motion-control-open-source-libraries-map.md
sources:
  - ../../sources/repos/plcopen_pyplcopen.md
  - ../../sources/blogs/wechat_qt_adventure_cpp_motion_control_libs_2026-11-02.md
summary: "plcopen（PyPI 名 pyplcopen）是现代 C++17 header-only 的 PLCopen 风格运动控制内核，含时间最优 OTG、前瞻规划、轴与组状态机、功能块，以及 IEC 61131-3 ST 编译器 + 确定性字节码 VM；Python 包是其仿真门面。"
---

# pyplcopen / plcopen 运动控制内核

**pyplcopen / plcopen 运动控制内核**（[https://github.com/lusipad/plcopen](https://github.com/lusipad/plcopen)）是 [Qt历险记《C/C++ 运动控制开源库分类整理》](https://mp.weixin.qq.com/s/RIXXIltQ0ABoBO_OVLZTZw) 中「轨迹规划库」一类的项目。本页以**一手资料**为准，文章说法放在「文章说法核对」里对照。

## 一句话定义

**plcopen（PyPI 名 pyplcopen）是现代 C++17 header-only 的 PLCopen 风格运动控制内核，含时间最优 OTG、前瞻规划、轴与组状态机、功能块，以及 IEC 61131-3 ST 编译器 + 确定性字节码 VM；Python 包是其仿真门面。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| OTG | Online Trajectory Generation | 在线轨迹生成 |
| PTP | Point-To-Point | 点到点运动 |

## 为什么重要

- 在文章的选型建议里属于「轨迹规划库」；横向对比见 [C/C++ 运动控制开源库地图：轨迹生成、动力学、工业总线与 ROS 栈（一手资料核对版）](../overview/cpp-motion-control-open-source-libraries-map.md)。

## 一手资料

| 项 | 内容 |
|----|------|
| **仓库 / 官方来源** | [https://github.com/lusipad/plcopen](https://github.com/lusipad/plcopen) |
| **许可（核查）** | Apache-2.0（LICENSE：Apache License 2.0；README「许可：Apache License 2.0」） |
| **最近提交** | 2026-11-02 |
| **论文 / 文档** | 无论文；PyPI 项目页 pypi.org/project/pyplcopen（摘要：PLCopen motion control kernel — Python simulation facade） |

**一手描述：** README：C++17 header-only 运动控制内核；实时基础设施、时间最优 OTG 与前瞻规划、轴 / 组状态机、PLCopen 风格功能块与 ST 编译器 + 字节码 VM；周期路径零分配 / 零锁 / 无异常；是可嵌入库而非完整 PLC 运行时；PyPI 包为 `pyplcopen`，作者 lusipad。

## 文章说法核对

- **文章：** 语言 C++17 header-only、Python 封装；许可 MIT；PLCopen 运动内核（PTP、直线、圆弧、前瞻、连续插补、电子凸轮、同步、回零、轴组状态机），零分配实时周期；适用自研运动控制器、EtherCAT 上位机，纯算法不含总线驱动。
- **名称对应**：文章写的「pyplcopen」是 PyPI 包名，真实源码仓库是 **lusipad/plcopen**（PyPI 页面 Repository 链接指向它）；Python 侧是仿真门面，内核是 C++17。
- **许可不一致**：文章写 MIT；仓库 LICENSE 与 README 均为 **Apache-2.0**。
- **EtherCAT 尚未完成**：README 状态表写 EtherCAT「🔴 未开工」、是最大剩余软件块；文章把它列为「EtherCAT 上位机」适用场景，目前只能与外部 EtherCAT 主站搭配。
- 截至 2026-12-02 核查，README 标明正式版为 v0.22.0（PyPI `pyplcopen==0.22.0`，仓库快照 `a0a1c47`）；项目尚处 0.x 阶段，文章未提成熟度。

## 核心原理与机制

- **C++17 分层零分配内核（`core/`）**：包含时间最优在线轨迹规划（`core/otg/time_optimal.h` / `profile1d.h`）、单轴与轴组状态机（`core/axis/`）、PLCopen 功能块（`core/fb/`）以及 IEC 61131-3 结构化文本编译器与确定性字节码虚拟机（`core/st/{compile.h,vm.h}`），保障实时周期路径零堆分配与零锁；
- **Python 仿真门面（`python/pyplcopen.cpp`）**：通过 `pybind11` 将 `AxisSim`、`JointStreamSim`、`CycleConfig` 与 `LanguageDocument` 暴露给 Python，用于桌面离线验证与 MuJoCo 协同流式测试。

## 机制与架构图

```mermaid
flowchart TD
    ST["IEC 61131-3 ST 编译器"] --> VM["确定性字节码 VM"]
    PY["Python 仿真门面 (pyplcopen)"] --> K["C++17 Header-Only 运动控制内核"]
    VM --> K
    K --> K1["时间最优 OTG 与前瞻规划"]
    K --> K2["轴与组状态机 / PLCopen 功能块"]
    K1 --> BUS["搭配外部 EtherCAT 主站 (仓内 EtherCAT 未开工)"]
    K2 --> BUS
```

## 源码运行时序图

基于官方仓 [`lusipad/plcopen`](https://github.com/lusipad/plcopen)（核对提交 `a0a1c47`，v0.22.0）Python 绑定 `python/pyplcopen.cpp` 与 `core/{axis,otg,st}` 整理：

```mermaid
sequenceDiagram
    participant User as C++ 控制器 / Python (pyplcopen)
    participant Sim as AxisSim / JointStreamSim (pyplcopen.cpp)
    participant FB as PLCopen 功能块 & 状态机 (core/fb, core/axis)
    participant OTG as TimeOptimal / Profile1D (core/otg)
    participant ST as ST 编译器与字节码 VM (core/st/vm.h)

    opt 使用 IEC 61131-3 ST 逻辑
        User->>ST: LanguageDocument 解析编译为确定性字节码并绑定过程映像引脚
        ST->>FB: 周期步进驱动轴/组功能块指令
    end
    User->>Sim: move_absolute() / move_velocity() / halt() 下发 AxisCommand
    Sim->>FB: submit_and_wait() 提交命令并更新轴状态机
    loop 实时定周期循环 (CycleConfig)
        FB->>OTG: 零堆分配求解满足速度/加速度/加加速度约束的时间最优轨迹
        OTG-->>Sim: 输出逐周期目标位置/速度/加速度给仿真器或外部总线主站
    end
```

## 工程实践

- **编译与嵌入边界**：C++ 侧可直接以 CMake `find_package(plcopen)` / FetchContent 或 header-only 引入 `core/`；Python 侧直接 `pip install pyplcopen` 做无硬件轨迹与 ST 逻辑仿真回归；
- **搭配 EtherCAT 使用**：仓内不带工业以太网实时网卡驱动，硬件控制周期需自行将 `Axis` 目标输出桥接到 SOEM / IgH EtherCAT 主站 PDO。

## 局限

- **总线驱动尚待补齐**：仓内 EtherCAT 模块处于未开工状态，无法开箱单独直驱工业伺服从站；
- **尚处 0.x 快速演进期**：接口及规范覆盖矩阵仍在按版本迭代，生产集成前建议锁定 release tag 并核对 `STATUS.md` 与 `known-boundaries.md`。

## 关联页面

- [ethercat-protocol](../concepts/ethercat-protocol.md)
- [soem](../entities/soem.md)
- [igh-ethercat-master](../entities/igh-ethercat-master.md)
- [ruckig](../entities/ruckig.md)
- [cpp-motion-control-open-source-libraries-map](../overview/cpp-motion-control-open-source-libraries-map.md)
- [Time-Optimal Path Parameterization（TOPP）](../methods/time-optimal-path-parameterization.md)：plcopen 内核内置时间最优在线轨迹生成（OTG）与前瞻规划模块，面向多轴运动控制中的速度与加速度约束求解。
- [Robot Control System Architecture · 机器人控制系统架构](../methods/robot-control-architecture.md)：plcopen 提供轴与轴组状态机、功能块及零动态分配的周期执行内核，可嵌入实时运动控制系统架构。

## 参考来源

- [plcopen_pyplcopen.md](../../sources/repos/plcopen_pyplcopen.md)
- [wechat_qt_adventure_cpp_motion_control_libs_2026-11-02.md](../../sources/blogs/wechat_qt_adventure_cpp_motion_control_libs_2026-11-02.md)
- [原文（微信公众号）](https://mp.weixin.qq.com/s/RIXXIltQ0ABoBO_OVLZTZw)

## 推荐继续阅读

- [lusipad/plcopen GitHub（v0.22.0）](https://github.com/lusipad/plcopen) · [PyPI `pyplcopen`](https://pypi.org/project/pyplcopen/)
