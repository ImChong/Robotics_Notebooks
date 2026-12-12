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
  - ../../sources/repos/hesailidar_sdk_2_0.md
original:
  - ../../sources/repos/hesailidar_sdk_2_0.md
summary: "禾赛科技 开源项目 HesaiLidar_SDK_2.0（SDK/驱动）：提供禾赛激光雷达数据接收、解析和点云输出SDK，为机器人定位、感知和避障提供传感器输入。…"
institutions:
  - hesai
---

# Hesai LiDAR SDK 2.0｜禾赛雷达解包与点云 SDK

## 一句话定义

SDK 可接收在线 UDP 或回放 PCAP。示例在初始化后、启动前注册点云等回调；回调面向解码完成的帧，不是原始 UDP 包。

## 英文缩写速查

SDK（Software Development Kit）：软件开发工具包。

## 为什么重要

在把硬件引入系统之前，先用厂商示例区分设备端、接口端和应用端的问题。

## 核心原理

固定版本下的接口行为应与输入、输出及实际验证范围一起阅读。

## 工程实践

从 `test/test.cc` 的输入和型号参数开始，分别确认数据源、回调是否触发以及时间戳定义。用同一 PCAP 和配置检查帧数及点数，再连真机。

## 局限与风险

回放成功不验证网卡丢包、真机时间同步或整机外参。 本次为源码静态核对，未运行仿真或连接实机。

## 源码运行时序图

入口：`cd build && cmake .. && make`，运行示例 `./sample ../config/sample_config.example.ini`（可加第二个参数 `1` 启用 GPU）；源码为 `test/test.cc`。数据源由 INI 里的 `source_type` 决定（实时 UDP、PCAP、串口、TCP、ROS 包），下图画实时 UDP 路径。

```mermaid
sequenceDiagram
    participant T as test/test.cc main()
    participant SDK as driver/hesai_lidar_sdk.hpp HesaiLidarSdk
    participant LD as libhesai/Lidar/lidar.h Lidar
    participant SRC as libhesai/Source SocketSource
    participant PTC as libhesai/PtcClient PtcClient
    participant UP as libhesai/UdpParser（udpX_Y_parser）
    T->>T: LoadIniMap、ApplyToDriverParam 填 DriverParam
    T->>SDK: Init(param)
    T->>SDK: RegRecvCallback(lidarCallback、faultMessageCallback)
    SDK->>LD: 起 InitThread：lidar_ptr_->Init(param)
    LD->>SRC: new SocketSource(udp_port, host_ip, multicast) 并 Open
    LD->>LD: SetThreadNum 起 ReceiveUdpThread 与 ParserThread
    LD->>PTC: new PtcClient（use_ptc_connected 时）并起 InitSetPtc 线程
    LD->>LD: 读到首个包后 DecodePacket 识别雷达型号，创建对应 UdpParser
    LD->>PTC: LoadCorrectionForUdpParser 从雷达取校正文件；失败则 LoadCorrectionFile(本地 correction_file_path)
    T->>SDK: Start()：待初始化完成后起 Run 线程
    loop ReceiveUdpThread
        SRC-->>LD: source_->Receive 得到 UDP 包，放入 origin_packets_buffer_
    end
    loop Run 线程
        SDK->>LD: GetOnePacket
        SDK->>LD: DecodePacket（解析距离、方位、反射率等）
        LD->>UP: ComputeXYZI（ParserThread 或 HandleThread 并行算 x y z intensity；use_cuda 时走 gpu_parser_ptr_）
        SDK->>SDK: scan_complete 后 FrameProcess，MultiSend
        SDK-->>T: point_cloud_cb_(frame) 即 lidarCallback
    end
    T->>T: 等待 IsPlayEnded 或丢包统计时长到，再 sample.Stop()
```

图依据：HesaiTechnology/HesaiLidar_SDK_2.0@fbcd94a，读过 README.md、test/test.cc、driver/hesai_lidar_sdk.hpp、libhesai/Lidar/lidar.h（Init、ReceiveUdpThread、ParserThread、HandleThread 段）、CMakeLists.txt（可执行目标）。各型号 `UdpParser/*` 内部解码公式、`tool/`、`tool_ptc/`、GPU `.cu` 实现未读，图中未画。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人传感器接口与集成](../methods/robot-sensor-integration.md)：了解传感数据、时间和坐标接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照驱动与软件模块接入。

## 参考来源

- [HesaiLidar_SDK_2.0 源码归档](../../sources/repos/hesailidar_sdk_2_0.md)（<https://github.com/HesaiTechnology/HesaiLidar_SDK_2.0>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 源码核对（2026-11-02）：HesaiTechnology/HesaiLidar_SDK_2.0@fbcd94a，读过 README.md、test/test.cc、driver/hesai_lidar_sdk.hpp、libhesai/Lidar/lidar.h、CMakeLists.txt（可执行目标部分）；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [禾赛科技 官方组织](https://github.com/HesaiTechnology)
