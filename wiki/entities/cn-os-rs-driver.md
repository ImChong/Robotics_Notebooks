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
  - ../../sources/repos/rs_driver.md
original:
  - ../../sources/repos/rs_driver.md
summary: "速腾聚创 开源项目 rs_driver（SDK/驱动）：提供跨平台雷达驱动内核，为上层ROS或自定义应用解析速腾聚创雷达数据。…"
institutions:
  - robosense
---

# rs_driver｜速腾聚创雷达解码核心

## 一句话定义

独立 C++ 解码库把雷达包转为点云，`demo/demo_online.cpp` 展示参数、点云缓冲区回调以及异常回调的组合；不是 ROS 2 节点。

## 英文缩写速查

SDK（Software Development Kit）：软件开发工具包。

## 为什么重要

在把硬件引入系统之前，先用厂商示例区分设备端、接口端和应用端的问题。

## 核心原理

固定版本下的接口行为应与输入、输出及实际验证范围一起阅读。

## 工程实践

先按型号设置 `RSDriverParam`，确认接收端口及回调所用缓冲区，再验证一帧时间戳与点数。对照 ROS 封装时不要把 ROS 消息队列当作驱动内部缓冲。

## 局限与风险

本次重核在线示例与 README，不对内核收包率或多雷达时钟精度作保证。 本次为源码静态核对，未运行仿真或连接实机。

## 源码运行时序图

入口：以 `-DCOMPILE_DEMOS=ON` 构建后运行 `demo_online`（源码 `demo/demo_online.cpp`；离线回放为 `demo_pcap`，多雷达为 `demo_online_multi_lidars`）。rs_driver 是 header-only 库，`LidarDriver<T>` 的实现在 `lidar_driver_impl.hpp`。下图为 Linux 在线雷达路径（默认 `select()` 接收）。

```mermaid
sequenceDiagram
    participant M as demo_online.cpp main()
    participant D as LidarDriver / LidarDriverImpl
    participant DF as DecoderFactory + Decoder
    participant IF as InputFactory + InputSock
    participant RT as InputSock::recvPacket 线程
    participant HT as LidarDriverImpl::processPacket 线程
    participant UT as 用户线程 processCloud
    M->>M: 填 RSDriverParam(input_type=ONLINE_LIDAR, msop 6699, difop 7788, imu 6688, lidar_type)
    M->>D: regPointCloudCallback / regExceptionCallback / regImuDataCallback
    M->>D: init(param)
    D->>DF: createDecoder(lidar_type)，注册异常回调与 splitFrame 回调
    D->>IF: createInput(...)，注册 packetGet / packetPut
    D->>IF: input_ptr_->init() 创建 msop/difop/imu socket
    M->>UT: std::thread(processCloud)
    M->>D: start()
    D->>HT: 启动 processPacket 线程
    D->>RT: input_ptr_->start() 启动 recvPacket 线程
    loop 收包
        RT->>D: cb_get_pkt_ 取空 Buffer(packetGet)
        RT->>RT: select() 收 UDP 包
        RT->>D: pushPacket -> packetPut(pkt_queue_)
    end
    loop 解包
        HT->>HT: pkt_queue_.popBatch
        HT->>DF: internalProcessPacket: 按包头分 MSOP / DIFOP / IMU
        DF->>D: MSOP 凑满一帧时调 splitFrame
        D->>M: cb_put_cloud_(driverReturnPointCloudToCallerCallback)
        M->>UT: stuffed_cloud_queue.push，processCloud 取出处理后归还 free_cloud_queue
    end
```

图依据：RoboSense-LiDAR/rs_driver@897b14d，读过 CMakeLists.txt（选项）、demo/CMakeLists.txt、demo/demo_online.cpp、src/rs_driver/driver/lidar_driver_impl.hpp（init、start、packetGet/Put、internalProcessPacket、processPacket、splitFrame）、driver/input/input.hpp 与 unix/input_sock_select.hpp（线程与回调部分）；各型号 decoder_*.hpp 的解码细节、PCAP 输入与 epoll 实现未读。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人传感器接口与集成](../methods/robot-sensor-integration.md)：了解传感数据、时间和坐标接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照驱动与软件模块接入。

## 参考来源

- [rs_driver 源码归档](../../sources/repos/rs_driver.md)（<https://github.com/RoboSense-LiDAR/rs_driver>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 源码核对（2026-11-02）：RoboSense-LiDAR/rs_driver@897b14d，读过 CMakeLists.txt、demo/demo_online.cpp、lidar_driver_impl.hpp、input/input.hpp、input/unix/input_sock_select.hpp；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [速腾聚创 官方组织](https://github.com/RoboSense-LiDAR)
