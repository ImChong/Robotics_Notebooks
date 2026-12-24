---
type: entity
tags: [lidar, imu, embedded, usb, open-source]
status: complete
updated: 2026-12-24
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

## 一手资料与版本

- [项目仓库（固定版本）](https://github.com/RemiFM/USB-LiDAR-VL53L9/tree/ba859fc2532783c2bff23a17267c933cf14fe245) · [固件](https://github.com/RemiFM/USB-LiDAR-VL53L9/tree/ba859fc2532783c2bff23a17267c933cf14fe245/firmware) · [浏览器应用](https://github.com/RemiFM/USB-LiDAR-VL53L9/tree/ba859fc2532783c2bff23a17267c933cf14fe245/application) · [PCB/生产文件](https://github.com/RemiFM/USB-LiDAR-VL53L9/tree/ba859fc2532783c2bff23a17267c933cf14fe245/pcb)
- ST：[VL53L9CX 数据表](https://www.st.com/resource/en/datasheet/vl53l9cx.pdf) · [LSM6DSV16BX 数据表](https://www.st.com/resource/en/datasheet/lsm6dsv16bx.pdf) · [STM32C552KE](https://www.st.com/en/microcontrollers-microprocessors/stm32c552ke.html)
- [第三方 UNO Q 主机实现与验证](https://github.com/Rau7han/VL53L9-UNO-Q-LiDAR)

2026-12-24 核对：相对上次收录版本，当前上游仅有一笔 README 更新，未改变 PCB 或固件。作者 README 标明 Validated 并感谢 Rau7han 首次板级验证；这不等于第三方认证。购买入口仍为即将提供，而非已确认可订购。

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

## 开源硬件与协议边界

公开文件含 KiCad 原理图、PCB、BOM、贴装坐标、IPC 网表、Gerber 与装配图，生产包中的铜层包含正背面及四个内层。BOM 对应 VL53L9CXV0VE/1、STM32C552KEU6、LSM6DSV16BXTR。项目自有设计和代码为 MIT，但 ST 传感器驱动及闭源转换库分别受自身许可约束。

## 核心机制

STM32C552KEU6 从雷达与 IMU 采集数据；雷达链路优先用 12 MHz I3C，有 I²C 回退。USB CDC 帧用统一序列号、MCU 上电后微秒时间戳、长度及 CRC-32 封包。板端不计算深度，主机使用对应传感器的工厂标定及 ST 库将原始雷达帧变换为深度、反射率与三维点。上游在 54×42 区、12 MHz I3C 下报告约 35 雷达帧/秒、120 个 IMU 样本/秒、约 520 kB/s USB 吞吐。

| 数据或接口 | 代码中可核对的含义 |
|---|---|
| LiDAR | 54×42 共 2268 个区；12 B 前缀 + 14842 B 原始传感器帧（包含末尾元数据）；协议头 20 B、CRC 4 B；整帧 14878 B |
| IMU | 32 B 载荷：采样计数、三轴加速度（mg）、三轴角速度（mdps）、温度（°C）；1 ms 查询调度不等于实际 120 Hz 的传感器输出速率 |
| 标定 | 独立 2332 B 标定载荷，浏览器转换前校验长度 |
| 时间 | MCU 上电后的微秒计时；雷达使用数据就绪查询时刻，不是外部触发同步或主机墙钟 |
| 状态 | 36 B 状态载荷，约每秒发送一次；序号于发送开始时递增，队列前端丢弃不能只靠主机序号判断，需结合状态计数 |
| 主机 | Web Serial 读取 CDC 字节流；解析、CRC 校验及失步重同步；ST WASM 将有效区转为以毫米为单位的深度和三维点 |

主机源代码对帧元数据、ABI、标定长度进行检查；无效深度区用 NaN 表示，不应视作自由空间。可选时间域降噪在帧跳过时复位，姿态显示使用加速度与陀螺仪，不输出全局定位。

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

从固件手册的 `stream_check.py` 检查帧率、CRC 与序号缺口，再用 Chrome 或 Edge 的 Web Serial 连接查看器。浏览器支持保存并回放原始二进制包；回放与实时流共用数据处理入口。上次（2026-12-02）在 Node 24 上通过应用 `npm run build`；本次仅核对现行源码、文件和证据，未重跑构建、连接硬件或刷写固件。接机器人时还需另行验证时钟映射、安装外参和实际距离误差。建议用已知距离的哑光与反光目标分开检查无效区及距离偏差，同时在移动平台上记录雷达与 IMU 各自的时间戳、丢帧和同步误差；USB 接通不等于具备导航精度。

第三方 Rau7han 的 UNO Q 实现由板端 STM32 运行固件、UNO Q Linux 主机运行独立仪表盘；其验证文档报告此前收到约 35–36 fps，2026 年 11 月 2 日打包工作没有再做硬件实验。该结果并非本项目的独立复现或精度测试。固件附带的 `stream_check.py` 检查 CRC、两路数据及缺口；其成功退出不意味着所有缺口或板端丢帧均为零。

## 局限与风险

- ST VL53L9CX 数据表 Rev 9（2026-10）给出 55°×42° 视场和最高 100 Hz，不能与最大测距同时理解为板级保证。表 9 的高帧率配置是 54×42、100 fps、4 ms、5 m（5 klx）；房间测绘配置为 30 fps、最高 8 m。表 23 的 17% 反射目标典型距离在暗环境、4 ms 为 8.8 m，在 1.25 W/m² 环境、10 ms 为 8.0 m。环境、曝光、分辨率、反射率和配置均影响测距，应用实际是约 35 fps。
- 器件精度、重复性、可检测距离、设备吞吐和端到端延时是不同指标；厂商数据和作者上游报告不能直接替代整板实测。
- IMU 无磁力计，查看器的航向角是相对量且会漂移；姿态补偿不是完整的雷达惯性里程计。
- 仓库自有软硬件为 MIT；ST 处理库的 SLA0111 只授权与 ST 传感器配合使用，并对二进制再分发有保留声明要求。

## 关联页面

- [机器人传感器接口与集成](../methods/robot-sensor-integration.md)：核对采集时间、坐标系与单位。
- [激光雷达与里程计融合](../methods/lidar-odometry-fusion.md)：将传感数据用于状态估计还需要的步骤。
- [激光雷达感知](../concepts/lidar-sensing.md)：对比面阵近距测量与其他雷达形态。

## 参考来源

- [作者仓库及技术手册归档](../../sources/repos/usb-lidar-vl53l9.md)

## 推荐继续阅读

- [固件说明](https://github.com/RemiFM/USB-LiDAR-VL53L9/blob/ba859fc2532783c2bff23a17267c933cf14fe245/firmware/README.md)：从原始协议核对实际采样与丢包。
- [浏览器查看器说明](https://github.com/RemiFM/USB-LiDAR-VL53L9/blob/ba859fc2532783c2bff23a17267c933cf14fe245/application/README.md)：核对坐标约定、校准与回放格式。
