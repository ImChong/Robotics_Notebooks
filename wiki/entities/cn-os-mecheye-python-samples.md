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
  - ../../sources/repos/mecheye_python_samples.md
original:
  - ../../sources/repos/mecheye_python_samples.md
summary: "梅卡曼德 开源项目 mecheye_python_samples（数据采集/工具）：提供Mech-Eye API的Python示例，覆盖相机连接、图像和点云采集以及常见参数设置。…"
institutions:
  - mech-mind
---

# Mech-Eye Python Samples｜梅卡曼德 Python 相机示例

## 一句话定义

这是相机 SDK 的 Python 示例，不是传感器 SDK 实现。面阵相机文档将连接与 2D/3D 采集、点云保存拆为不同入口。

## 英文缩写速查

SDK（Software Development Kit）：软件开发工具包。

## 为什么重要

在把硬件引入系统之前，先用厂商示例区分设备端、接口端和应用端的问题。

## 核心原理

固定版本下的接口行为应与输入、输出及实际验证范围一起阅读。

## 工程实践

先运行 `area_scan_3d_camera/basic/connect_and_capture_images.py` 核对 2D/3D 采集结果，再用 `capture_point_cloud.py` 核对点云与是否附带颜色。按示例明确检查采集和保存的返回状态。

## 局限与风险

公开的是示例代码；相机 SDK 二进制、兼容机型及运行时条件分别确认。 本次为源码静态核对，未运行仿真或连接实机。

## 源码运行时序图

入口：`pip install MechEyeAPI` 并安装 Mech-Eye SDK 后，进入 `area_scan_3d_camera/` 运行 `python connect_and_capture_images.py`（README 的运行方式为 `python sample_name.py`；本仓库样例按 `basic/`、`advanced/`、`util/` 分目录，此处以 `basic/connect_and_capture_images.py` 与 `basic/capture_point_cloud.py` 为代表）。`find_and_connect`、`show_error` 等辅助函数来自 `mecheye.area_scan_3d_camera_utils` / `mecheye.shared`（pip 包，不在本仓库内，其内部未读）。

```mermaid
sequenceDiagram
    participant S as basic/connect_and_capture_images.py (ConnectAndCaptureImages.main)
    participant U as mecheye.area_scan_3d_camera_utils
    participant Cam as mecheye.area_scan_3d_camera.Camera
    participant HW as Mech-Eye 工业 3D 相机
    S->>Cam: Camera()
    S->>U: find_and_connect(camera)（列出相机并按序号选择）
    U->>Cam: 连接所选相机
    Cam->>HW: 建立连接
    S->>Cam: get_camera_resolutions(CameraResolutions)
    S->>Cam: capture_2d(Frame2D)
    Cam->>HW: 触发 2D 采集
    HW-->>S: frame2d.get_color_image()
    S->>U: confirm_capture_3d()（用户确认后才继续）
    S->>Cam: capture_3d(Frame3D)
    Cam->>HW: 触发 3D 采集
    HW-->>S: frame3d.get_depth_map() / get_untextured_point_cloud()
    S->>Cam: disconnect()
    Note over S,Cam: basic/capture_point_cloud.py 将 capture_3d 换成 capture_2d_and_3d(Frame2DAnd3D)，<br/>再 save_untextured_point_cloud / save_textured_point_cloud(FileFormat_PLY, 文件名)
```

图依据：mecheye_python_samples@0b6a0b2，读过 README.md、area_scan_3d_camera/README.md、area_scan_3d_camera/basic/connect_and_capture_images.py、area_scan_3d_camera/basic/capture_point_cloud.py。`profiler/` 目录样例与其余 advanced/util 样例未读；与相机之间的通信协议由闭源 `MechEyeAPI` 实现，不在本仓库内，图中 HW 一列为概念性参与者。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人传感器接口与集成](../methods/robot-sensor-integration.md)：对照相关方法与适用场景。
- [机器人视觉感知流程](../methods/robot-visual-perception.md)：对照相关方法与适用场景。

## 参考来源

- [mecheye_python_samples 源码归档](../../sources/repos/mecheye_python_samples.md)（<https://github.com/MechMindRobotics/mecheye_python_samples>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 源码核对（2026-11-02）：MechMindRobotics/mecheye_python_samples@0b6a0b2，读过 README.md、area_scan_3d_camera/README.md、area_scan_3d_camera/basic/connect_and_capture_images.py、area_scan_3d_camera/basic/capture_point_cloud.py；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [梅卡曼德 官方组织](https://github.com/MechMindRobotics)
