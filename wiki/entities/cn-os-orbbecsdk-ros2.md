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
  - ../../sources/repos/orbbecsdk_ros2.md
summary: "将奥比中光 SDK 的 RGB、深度等相机流接到 ROS 2；Gemini 2 启动文件是具体参数示例。"
institutions:
  - orbbec
original:
  - ../../sources/repos/orbbecsdk_ros2.md
---

# OrbbecSDK ROS 2 Wrapper｜奥比中光相机 ROS 2 封装

## 一句话定义

将奥比中光 SDK 的 RGB、深度等相机流接到 ROS 2；Gemini 2 启动文件是具体参数示例。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SDK | Software Development Kit | 底层相机接口 |
| RGB | Red Green Blue | 颜色流 |
| TF | Transform Framework | 坐标变换关系 |

## 为什么重要

相机 USB 枚举成功和 ROS 图像在目标分辨率稳定发布不是同一个验证。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第五层** 分组。

## 核心原理

设备驱动根据选择条件打开相机；相机节点配置流并把 SDK 帧转为 ROS 图像与相机参数。

| 字段 | 内容 |
|------|------|
| 机构 | 奥比中光 |
| 类别 | SDK/驱动 |
| 官方组织 | https://github.com/orbbec |

## 工程实践

区分设备序列号、流配置、图像对齐、坐标帧与时间同步，对照指定型号和固件。

固定 [源码快照](https://github.com/orbbec/OrbbecSDK_ROS2/tree/c153462518ad674650bafa4464fda72c27ab797a) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

不能由启动配置推出硬件同步精度或设备在满带宽下可持续运行。

许可：根目录 Apache-2.0，相机固件和 SDK 依赖的条款另查。 本次仅静态核对。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人软件系统集成](../methods/robot-software-integration.md)：对照通信、驱动与运行接口。
- [机器人视觉感知](../methods/robot-visual-perception.md)：了解视觉观测与机器人接口。

## 源码运行时序图

入口：`ros2 launch orbbec_camera gemini2.launch.py`（机型对应的 launch 文件见 `orbbec_camera/launch/`）。launch 文件既可起独立 Node（可执行文件 `orbbec_camera_node`），也可起 `ComposableNodeContainer` 加载插件 `orbbec_camera::OBCameraNodeDriver`。

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户（ros2 launch）
    participant L as launch/gemini2.launch.py
    participant C as component_container / orbbec_camera_node
    participant D as OBCameraNodeDriver（ob_camera_node_driver.cpp）
    participant SDK as libOrbbecSDK（ob::Context / ob::Pipeline）
    participant N as OBCameraNode（ob_camera_node.cpp）
    participant R as ROS2 话题（image / pointcloud / imu / tf）
    U->>L: 启动 launch 文件
    L->>C: 创建容器或独立节点
    C->>D: 构造并调用 init()
    D->>SDK: 创建 ob::Context（扩展目录、日志、设备枚举）
    D->>SDK: registerDeviceChangedCallback
    D->>D: create_wall_timer → checkConnectTimer；query_thread_ → queryDevice
    D->>SDK: ctx_->queryDeviceList()
    SDK-->>D: DeviceList
    D->>D: onDeviceConnected / queryDevice → startDevice → selectDevice
    D->>D: initializeDevice(device)
    D->>N: make_unique OBCameraNode(this, device_, parameters_)
    N->>N: setupDevices，loadConfigJson，setupProfiles，setupPublishers
    D->>N: startIMU()，startStreams()
    N->>SDK: pipeline_->start(config, onNewFrameSetCallback)
    loop 每个 FrameSet
        SDK-->>N: onNewFrameSetCallback(frame_set)
        N->>N: processDepthFrameFilter / processColorFrameFilter 等后处理
        N->>N: onNewFrameCallback(frame, stream_index)
        N->>R: image_publishers_ publish（点云、元数据同理）
    end
```

图依据：OrbbecSDK/OrbbecSDK_ROS2@c153462，读过 `README.MD`、`orbbec_camera/launch/gemini2.launch.py`、`orbbec_camera/src/ob_camera_node_driver.cpp`、`orbbec_camera/src/ob_camera_node.cpp`（未运行）。

## 参考来源

- [OrbbecSDK_ROS2 源码归档](../../sources/repos/orbbecsdk_ros2.md)（<https://github.com/orbbec/OrbbecSDK_ROS2>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 本轮固定源码、核对范围与边界见上方原始归档。

## 推荐继续阅读

- [奥比中光 官方组织](https://github.com/orbbec)
