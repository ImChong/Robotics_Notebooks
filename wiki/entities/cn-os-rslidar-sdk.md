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
  - ../../sources/repos/rslidar_sdk.md
summary: "把速腾聚创驱动解码的数据接入 ROS 消息层，支持按配置区分设备输入或录包输入。"
institutions:
  - robosense
original:
  - ../../sources/repos/rslidar_sdk.md
---

# RoboSense rslidar_sdk｜速腾聚创雷达 ROS 接入

## 一句话定义

把速腾聚创驱动解码的数据接入 ROS 消息层，支持按配置区分设备输入或录包输入。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SDK | Software Development Kit | 传感器开发接口 |
| PCAP | Packet Capture | 离线原始包 |
| UDP | User Datagram Protocol | 接收雷达数据包的网络协议 |

## 为什么重要

区分 UDP/PCAP 原始包、驱动解码帧与 ROS 点云，有助于定位数据丢失发生在哪一层。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第五层** 分组。

## 核心原理

节点读取 YAML 并构建管理器，驱动源把完成的帧交给上层目标端发布。 源码中 ROS 目标端独立于驱动源；.gitmodules 指向 src/rs_driver，该快照锁在 897b14d3；不能用单独的 rs_driver 仓库代替本 ROS 适配。

| 字段 | 内容 |
|------|------|
| 机构 | 速腾聚创 |
| 类别 | SDK/驱动 |
| 官方组织 | https://github.com/RoboSense-LiDAR |

## 工程实践

核对传感器型号、包来源、目标 ROS 版本及各项话题，然后用已知录包检查帧字段。

固定 [源码快照](https://github.com/RoboSense-LiDAR/rslidar_sdk/tree/8b4b4b7ff910799260347821084c59e1c73d50d5) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

仅是雷达接入，点云不自带可验证的定位质量；上游 rs_driver 依赖版本也需锁定。

许可：根目录 BSD 3-Clause；rs_driver 子模块单独锁定版本。 本次仅静态核对。

## 源码运行时序图

入口：ROS2 下 `ros2 launch rslidar_sdk start.py`（`launch/start.py` 启动可执行文件 `rslidar_sdk_node`，参数 `config_path` 指向 `config/config.yaml`）；ROS1 为 `launch/start.launch`。下图以 `msg_source: 1`（在线雷达）+ `send_point_cloud_ros: true` 的默认配置为例；`rs_driver` 是子模块（`src/rs_driver`），图中只画 `rslidar_sdk` 侧对它的调用。

```mermaid
sequenceDiagram
    participant Launch as launch/start.py
    participant Main as node/rslidar_sdk_node.cpp main()
    participant NM as NodeManager (src/manager/node_manager.cpp)
    participant SD as SourceDriver (source_driver.hpp)
    participant RSD as rs_driver LidarDriver 子模块
    participant Dst as DestinationPointCloudRos (source_pointcloud_ros.hpp)

    Launch->>Main: 启动 rslidar_sdk_node，传 config_path
    Main->>Main: rclcpp::init；YAML::LoadFile(config.yaml)
    Main->>NM: init(config)
    NM->>NM: 读 common.msg_source / send_point_cloud_ros
    loop 遍历 config 的 lidar 列表
        NM->>SD: make_shared SourceDriver(MSG_FROM_LIDAR) 后 init(lidar_config)
        SD->>SD: 解析 driver 段为 RSDriverParam（msop_port、lidar_type 等）
        SD->>RSD: regPointCloudCallback(getPointCloud, putPointCloud)
        SD->>SD: 启动 point_cloud_process_thread_
        SD->>RSD: init(driver_param)
        NM->>Dst: init(lidar_config) 创建 PointCloud2 publisher
        NM->>SD: regPointCloudCallback(dst)
    end
    Main->>NM: start()
    NM->>SD: start()
    SD->>RSD: start()
    Note over Main: 之后 g_cv.wait 阻塞，直到 SIGINT
    RSD-->>SD: putPointCloud(msg) 推入 point_cloud_queue_
    SD->>SD: processPointCloud 线程 popWait 取出
    SD->>Dst: sendPointCloud(*msg)（Source::sendPointCloud 遍历 pc_cb_vec_）
    Dst-->>Dst: toRosMsg 后 pub_->publish，话题默认 /rslidar_points
    SD->>SD: free_point_cloud_queue_.push(msg) 回收缓冲
```

图依据：RoboSense-LiDAR/rslidar_sdk@8b4b4b7，读过 `node/rslidar_sdk_node.cpp`、`src/manager/node_manager.cpp`、`src/source/source.hpp`、`src/source/source_driver.hpp`、`src/source/source_pointcloud_ros.hpp`（ROS2 分支）、`config/config.yaml`、`launch/start.py`、`.gitmodules`；`rs_driver` 子模块内部（UDP 收包与解码）未读，故不画。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人传感器接口与集成](../methods/robot-sensor-integration.md)：了解传感数据、时间和坐标接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照通信、驱动与运行接口。

## 参考来源

- [rslidar_sdk 源码归档](../../sources/repos/rslidar_sdk.md)（<https://github.com/RoboSense-LiDAR/rslidar_sdk>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

- 本轮固定源码、核对范围与边界见上方原始归档。

## 推荐继续阅读

- [速腾聚创 官方组织](https://github.com/RoboSense-LiDAR)
