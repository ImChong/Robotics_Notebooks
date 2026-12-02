---
type: entity
tags: [lidar, imu, embedded, usb, open-source]
status: complete
updated: 2026-12-02
project_id: usb-lidar-vl53l9
code: https://github.com/RemiFM/USB-LiDAR-VL53L9
original:
  - ../../sources/repos/usb-lidar-vl53l9.md
sources:
  - ../../sources/repos/usb-lidar-vl53l9.md
related:
  - ../methods/robot-sensor-integration.md
  - ../methods/lidar-odometry-fusion.md
  - ../concepts/lidar-sensing.md
summary: "用 STM32 将 VL53L9CX 面阵直接飞行时间雷达与六轴 IMU 通过 USB 串行协议送往主机，用浏览器端 WASM 和工厂标定换算深度。"
---

# USB-LiDAR-VL53L9 · USB-C 面阵飞行时间测距与惯性测量模块

*USB-C Multizone Time-of-Flight and Inertial Sensing*

## 一句话定义

USB-LiDAR-VL53L9 把 VL53L9CX 面阵飞行时间雷达和六轴 IMU 装到 34 × 30 mm 的 USB-C 板上，由主机将原始测距数据转为可视化深度图与点云。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| dToF | Direct Time of Flight | 用光的往返飞行时间估计距离 |
| IMU | Inertial Measurement Unit | 测量三轴加速度和三轴角速度 |
| USB CDC | USB Communications Device Class | 在主机侧提供虚拟串口 |
| CRC | Cyclic Redundancy Check | 检查协议传输中的数据错误 |
| WASM | WebAssembly | 浏览器中的 ST 深度转换模块 |

## 为什么重要

适合验证小型平台的近距点云与惯性采集链路。硬件、固件和主机工具都有公开入口，可以直接对照帧时间、丢包和轴向；查看器并不提供定位建图结果。

## 核心机制

STM32C552KEU6 从雷达与 IMU 采集数据；雷达链路优先用 12 MHz I3C，有 I²C 回退。USB CDC 帧用统一序列号、MCU 上电后微秒时间戳、长度及 CRC-32 封包。板端不计算深度，主机使用对应传感器的工厂标定及 ST 库将原始雷达帧变换为深度、反射率与三维点。上游在 54×42 区、12 MHz I3C 下报告约 35 雷达帧/秒、120 个 IMU 样本/秒、约 520 kB/s USB 吞吐。

```mermaid
flowchart LR
  L["VL53L9CX 原始帧"] --> M["STM32C552 采集与封包"]
  I["六轴 IMU 样本"] --> M
  M --> U["USB CDC 字节流"]
  U --> P["浏览器解析与 CRC 校验"]
  P --> W["ST WASM 使用工厂标定换算深度"]
  W --> V["点云、深度图与俯视图"]
  P --> T["IMU 采样与姿态视图"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant F as firmware/main.c 与 app/app.c
  participant S as transport/serial.ts
  participant P as protocol/binary.ts
  participant A as application/src/main.ts
  participant W as processing/lidar.ts
  A->>S: 连接后请求设备信息和标定并启用两路采集
  S->>F: 写入 USB CDC 命令
  F-->>S: 标定包及采集帧
  S->>P: serial.data 到 parser.push
  P->>A: 有效包交给 handlePacket
  A->>W: setCalibration 后调用 process
  W-->>A: 深度和点云交给视图
```

## 工程实践

从固件手册的 `stream_check.py` 检查帧率、CRC 与序号缺口，再用 Chrome 或 Edge 的 Web Serial 连接查看器。浏览器支持保存并回放原始二进制包；回放与实时流共用数据处理入口。本次核对在 Node 24 上通过应用 `npm run build`，未连接硬件或刷写固件。接机器人时还需另行验证时钟映射、安装外参和实际距离误差。建议用已知距离的哑光与反光目标分开检查无效区及距离偏差，同时在移动平台上记录雷达与 IMU 各自的时间戳、丢帧和同步误差；USB 接通不等于具备导航精度。

## 局限与风险

- 55°×42° 视场与 5 cm–8.8 m 是器件规格，不能作为任意目标材质与光照下的实测保证。
- IMU 无磁力计，查看器的航向角是相对量且会漂移；姿态补偿不是完整的雷达惯性里程计。
- 仓库自有软硬件为 MIT；ST 处理库的 SLA0111 只授权与 ST 传感器配合使用，并对二进制再分发有保留声明要求。

## 关联页面

- [机器人传感器接口与集成](../methods/robot-sensor-integration.md)：核对采集时间、坐标系与单位。
- [激光雷达与里程计融合](../methods/lidar-odometry-fusion.md)：将传感数据用于状态估计还需要的步骤。
- [激光雷达感知](../concepts/lidar-sensing.md)：对比面阵近距测量与其他雷达形态。

## 参考来源

- [作者仓库及技术手册归档](../../sources/repos/usb-lidar-vl53l9.md)

## 推荐继续阅读

- [固件说明](https://github.com/RemiFM/USB-LiDAR-VL53L9/blob/39a2dd4e7c7c7ae66775648af1e4133274bc5a8b/firmware/README.md)：从原始协议核对实际采样与丢包。
- [浏览器查看器说明](https://github.com/RemiFM/USB-LiDAR-VL53L9/blob/39a2dd4e7c7c7ae66775648af1e4133274bc5a8b/application/README.md)：核对坐标约定、校准与回放格式。
