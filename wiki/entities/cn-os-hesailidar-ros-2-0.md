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
  - ../../sources/repos/hesailidar_ros_2_0.md
summary: "把禾赛 SDK 的帧转换成 ROS 点云，在配置中将设备输入与输出主题分开。"
institutions:
  - hesai
original:
  - ../../sources/repos/hesailidar_ros_2_0.md
---

# HesaiLidar ROS 2.0 Driver｜禾赛激光雷达 ROS 驱动

## 一句话定义

把禾赛 SDK 的帧转换成 ROS 点云，在配置中将设备输入与输出主题分开。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SDK | Software Development Kit | 主机端雷达接口 |
| PCAP | Packet Capture | 原始包录制文件 |
| PTP | Precision Time Protocol | 设备时间同步协议 |

## 为什么重要

采包、解码和 ROS 发布是不同阶段，定位时不要只看最终点云是否有消息。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第五层** 分组。

## 核心原理

节点按配置初始化传感器源；帧回调从 SDK 获取解码结果，再由 ROS 适配代码构建点云消息。 该驱动树的 SDK gitlink 指向 357ff14c，不是旧图注所引用的另一快照；本页验证 ROS 封装，不将子模块内部线程或解码过程当作当前快照已核实行为。

| 字段 | 内容 |
|------|------|
| 机构 | 禾赛科技 |
| 类别 | 工程与工具 |
| 官方组织 | https://github.com/HesaiTechnology |

## 工程实践

分别记录设备/回放输入、帧号和所用时钟；多雷达并用时核对主题与坐标系。

固定 [源码快照](https://github.com/HesaiTechnology/HesaiLidar_ROS_2.0/tree/3d54078a3d770004ef30ec2cacc26673f4172b22) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

不提供建图、里程计或无损传输保证；点云时标语义还受 SDK、设备与配置影响。

许可：Hesai 代码用修改版 BSD 条款；第三方组件的说明与 SDK 子模块单列。 本次仅静态核对。

## 源码运行时序图

入口：`ros2 launch hesai_ros_driver start.py`（ROS 1 为 `roslaunch hesai_ros_driver start.launch`；Dashing 用 `dashing_start.py`），拉起节点 `hesai_ros_driver_node` 与 rviz2。下图按 ROS 2 路径（`source_driver_ros2.hpp`）、`source_type: 1`（实时雷达）绘制。

```mermaid
sequenceDiagram
    participant L as launch/start.py
    participant N as node/hesai_ros_driver_node.cc main()
    participant M as src/manager/node_manager.cc NodeManager
    participant S as src/manager/source_driver_ros2.hpp SourceDriver
    participant SDK as HesaiLidar_SDK_2.0 HesaiLidarSdk（子模块 src/driver）
    participant ROS as ROS 2 话题
    L->>N: 启动 hesai_ros_driver_node（命名空间 hesai_ros_driver）
    N->>N: rclcpp::init；config_path 默认 config/config.yaml，可由参数 config_path 覆盖；YAML::LoadFile
    N->>M: Init(config)
    M->>S: 对 config 中 lidar 每一项 SourceDriver(DATA_FROM_LIDAR)->Init(lidar_config[i])
    S->>S: GetDriveYamlParam 填 DriverParam；创建 rclcpp::Node 与各 publisher（PointCloud2、IMU、丢包、PTP 等，按配置开关）
    S->>SDK: RegRecvCallback(SendPointCloud 等)；driver_ptr_->Init(driver_param)
    N->>M: Start()
    M->>S: Start()
    S->>SDK: HesaiLidarSdk::Start()
    loop SDK 的 Run 线程
        SDK-->>S: 回调交付解码帧，封装调用 SendPointCloud(frame)
        S->>ROS: pub_->publish(ToRosMsg(frame, frame_id))，字段 x y z intensity ring timestamp
    end
    N->>N: 主线程循环等待 IsPlayEnded() 或 SIGINT
    N->>M: Stop()，进而 SourceDriver::Stop → HesaiLidarSdk::Stop
```

图依据：HesaiTechnology/HesaiLidar_ROS_2.0@3d54078 的 ROS 端入口、管理器、配置与 SourceDriver；SDK gitlink 为 357ff14c0b4486d21ac0de0b218e34546276cacb，仅画到 SDK 边界。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人传感器接口与集成](../methods/robot-sensor-integration.md)：对照相关方法与适用场景。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照相关方法与适用场景。

## 参考来源

- [HesaiLidar_ROS_2.0 源码归档](../../sources/repos/hesailidar_ros_2_0.md)（<https://github.com/HesaiTechnology/HesaiLidar_ROS_2.0>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 本轮固定源码、核对范围与边界见上方原始归档。

## 推荐继续阅读

- [禾赛科技 官方组织](https://github.com/HesaiTechnology)
