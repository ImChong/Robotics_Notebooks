---
type: entity
status: complete
project_id: repo-ros-drivers-usb-cam
updated: '2026-12-10'
tags:
- repo
- github
summary: ros-drivers/usb_cam 的独立仓库级详情；面向 Linux V4L2 USB 摄像头的 ROS 2 官方驱动包，涵盖底层采集库、可组合组件节点、像素格式转换与多相机启动配置。
code: https://github.com/ros-drivers/usb_cam
repository_owner: ros-drivers
original:
- ../../sources/repos/repo-ros-drivers-usb-cam.md
sources:
- ../../sources/repos/repo-ros-drivers-usb-cam.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/robot-simulation-integration.md
---

# usb_cam 仓库详情 | ros-drivers/usb_cam

## 一句话定义

`ros-drivers/usb_cam` 是 ROS 2 生态下基于 Linux V4L2（Video4Linux2）接口的通用 USB 摄像头驱动功能包（v0.8.1），将采集与格式解码封装为无 ROS 依赖的 C++ 库并注册为可组合节点 `usb_cam::UsbCamNode`。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| V4L2 | Video4Linux2 | Linux 内核视频采集子系统接口，驱动底层通过 `linux/videodev2.h` 通信 |
| UVC | USB Video Class | USB 视频类标准；README 强调本包直接面向通用 V4L 设备而非仅限 UVC |
| MJPEG | Motion JPEG | 摄像头常用硬件压缩视频流格式，驱动通过 FFmpeg 解码或直接发布压缩消息 |
| QoS | Quality of Service | ROS 2 发布订阅通信服务质量配置 |

## 为什么重要

在机器人桌面端开发、机械臂手眼相机采集与教学平台搭建中，通用 USB 摄像头是最常见的视觉输入源。`usb_cam` 在当前 ROS 2 主分支采用库与节点分离设计，既支持标准 `image_transport` 与 `camera_info_manager` 标定管理、MJPEG 原始压缩流直出、动态参数热更新与 `set_capture` 启停服务，又通过 `rclcpp_components` 支持零拷贝进程内组合与多相机命名空间隔离启动。

## 核心机制与资料入口

- **分层构建与依赖（`CMakeLists.txt`、`package.xml`）**：
  - 底层库 `usb_cam`（`src/usb_cam.cpp`、`include/usb_cam/usb_cam.hpp`）：不链接 `rclcpp`，依赖 OpenCV 与 FFmpeg（`libavcodec`、`libavutil`、`swscale`），注册 `RGB8`、`YUYV`、`YUYV2RGB`、`UYVY`、`UYVY2RGB`、`MONO8`、`MONO16`、`Y102MONO8`、`RAW_MJPEG`、`MJPEG2RGB`、`M4202RGB` 等格式转换器。
  - ROS 2 节点库 `usb_cam_node`（`src/usb_cam_node.cpp`、`include/usb_cam/usb_cam_node.hpp`）：通过 `rclcpp_components_register_node` 注册插件 `usb_cam::UsbCamNode` 并生成可执行文件 `usb_cam_node_exe`；同时包含自定义消息 `msg/Format.msg`、辅助看图脚本 `scripts/show_image.py` 与多相机启动配置 `launch/camera.launch.py`。
- **节点生命周期与通信（`src/usb_cam_node.cpp`）**：构造函数声明相机参数（`video_device`、`pixel_format`、`io_method`、`framerate`、曝光/白平衡/对焦参数与 `skip_device_check`），创建 `image_transport::CameraPublisher`（基话题 `image_raw`）与 `set_capture`（`std_srvs/srv/SetBool`）服务；当 `pixel_format` 为 `mjpeg` 时额外创建 `image_raw/compressed` 与 `camera_info` 发布器，并在 `init()` 中校对可用 V4L2 设备、配置 `UsbCam` 后周期抓取并发布帧。

### 项目流程

```mermaid
flowchart LR
    Dev["V4L2 设备 (/dev/video0)"] -->|"mmap / read / userptr"| Lib["libusb_cam (OpenCV + FFmpeg 格式转换)"]
    Lib -->|"UsbCamNode (rclcpp_components)"| Pub{"消息发布路径"}
    Pub -->|"image_transport"| Raw["image_raw + camera_info"]
    Pub -->|"mjpeg 模式"| Comp["image_raw/compressed + camera_info"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Launch as "camera.launch.py / ros2 run"
    participant Node as "UsbCamNode (usb_cam_node.cpp)"
    participant Info as "CameraInfoManager"
    participant Cam as "UsbCam (usb_cam.cpp)"
    participant ROS as "ROS 2 Topics & Services"

    Launch->>Node: 启动 usb_cam_node_exe 并传入 YAML 参数
    Node->>Node: 声明 V4L2 / 图像参数并调用 get_params()
    Node->>Node: 创建 image_transport CameraPublisher 与 set_capture 服务
    Node->>Node: init() 加载 CameraInfoManager 标定信息
    Node->>Node: 校验 available_devices()（除非 skip_device_check=true）
    Node->>Cam: m_camera->configure(m_parameters, io_method) 与 set_v4l2_params()
    loop 定时器周期 update() / publish()
        Node->>Cam: 采集帧并按 pixel_format 转换编码
        Node->>ROS: 发布 image_raw (或 compressed) 与 camera_info
    end
```

*图依据：`CMakeLists.txt`、`include/usb_cam/usb_cam_node.hpp`、`src/usb_cam_node.cpp` 与 `launch/camera.launch.py`。*

## 工程实践

- **多相机启动与设备校验**：通过 `ros2 run` 的 `--remap __ns:=/usb_cam_0` 或修改 `launch/camera.launch.py` 中的 `CAMERAS` 列表即可并行启动多路相机；若设备节点为符号链接或容器透传设备，可利用 `skip_device_check` 与 `resolve_device_path()` 处理，但仍需确认容器 `/dev/video*` 权限。
- **平台支持边界**：README 明确说明仅官方支持 Linux 发行版与对应 ROS 2 版本，Windows 与 macOS 均标注为未测试验证状态；ROS 1 文档需移步 ROS Wiki 或对应历史分支。
- **许可证一致性**：GitHub 元数据因 `LICENSE` 首行格式识别为 `NOASSERTION`，但核对 `LICENSE` 正文为 BSD 2-Clause/3-Clause 风格条款，且 `CONTRIBUTING.md` 明确指出贡献按 3-Clause BSD 许可协议处理，`package.xml` 标为 `BSD`。

## 局限

- 本页基于固定提交 `772b25f4e2e8` 的源码、CMake 与 Launch 文件静态核对，未接入真实 V4L2 USB 摄像头运行 `colcon build`、驱动节点或 `gtest` 单元测试。
- 多路高分辨率相机同时采集时需注意 USB 控制器带宽上限（通常需优先选用 `mjpeg` 格式并合理限制帧率）。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [robot-simulation-integration](../methods/robot-simulation-integration.md)

## 参考来源

- [上游 GitHub](https://github.com/ros-drivers/usb_cam)
- [核对的 README](https://github.com/ros-drivers/usb_cam/blob/772b25f4e2e8f94f54501a32d36c3bffca56141d/README.md)
- [CMakeLists.txt](https://github.com/ros-drivers/usb_cam/blob/772b25f4e2e8f94f54501a32d36c3bffca56141d/CMakeLists.txt)
- [src/usb_cam_node.cpp](https://github.com/ros-drivers/usb_cam/blob/772b25f4e2e8f94f54501a32d36c3bffca56141d/src/usb_cam_node.cpp)
- [launch/camera.launch.py](https://github.com/ros-drivers/usb_cam/blob/772b25f4e2e8f94f54501a32d36c3bffca56141d/launch/camera.launch.py)
- [档案与版本信息](../../sources/repos/repo-ros-drivers-usb-cam.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
