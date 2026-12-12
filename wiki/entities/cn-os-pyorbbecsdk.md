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
  - ../../sources/repos/pyorbbecsdk.md
original:
  - ../../sources/repos/pyorbbecsdk.md
summary: "奥比中光 开源项目 pyorbbecsdk（SDK/驱动）：提供OrbbecSDK的Python绑定，便于快速构建深度感知、采集和标定工具。…"
institutions:
  - orbbec
---

# pyorbbecsdk｜奥比中光相机 Python 绑定

## 一句话定义

Python 绑定接收 C++ SDK 的帧和采集配置。示例从深度帧取 `get_depth_scale()`，再处理和渲染；显示伪彩不是可直接用于计算的米制深度。

## 英文缩写速查

SDK（Software Development Kit）：软件开发工具包。

## 为什么重要

在把硬件引入系统之前，先用厂商示例区分设备端、接口端和应用端的问题。

## 核心原理

固定版本下的接口行为应与输入、输出及实际验证范围一起阅读。

## 工程实践

保留原始深度与比例，单独检查尺寸与缺失像素，再用派生伪彩做可视化。记录 Python wheel、SDK 与设备固件版本。

## 局限与风险

本次只核对 Python 示例及绑定入口；不将其推断为 C++ SDK 的同步实现或端到端性能。 本次为源码静态核对，未运行仿真或连接实机。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人传感器接口与集成](../methods/robot-sensor-integration.md)：了解传感数据、时间和坐标接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照驱动与软件模块接入。

## 源码运行时序图

入口：`python examples/quick_start.py`（需先 `pip install pyorbbecsdk2 opencv-python numpy` 并连接 Orbbec 相机）。`pyorbbecsdk` 模块由 `src/pyorbbecsdk/*.cpp`（pybind11 绑定）封装 SDK 的 C++ 接口；SDK 核心实现在 `sdk/` 中为头文件与预编译库，内部流程不在本图范围内。

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户
    participant QS as examples/quick_start.py（main）
    participant UT as examples/utils.py（frame_to_bgr_image）
    participant PB as pyorbbecsdk 绑定（src/pyorbbecsdk/pipeline.cpp）
    participant SDK as libOrbbecSDK（sdk/ 预编译，核心实现不在仓库内）
    participant CV as OpenCV（cv2）
    U->>QS: python examples/quick_start.py
    QS->>PB: Pipeline()，pipeline.start()（无 Config 时读取 config/OrbbecSDKConfig.xml）
    PB->>SDK: Pipeline::start(config 或 nullptr)
    QS->>CV: namedWindow / resizeWindow("QuickStart Viewer")
    loop while True，直到按 Q 或 ESC
        QS->>PB: pipeline.wait_for_frames(1000)
        PB->>SDK: 取帧集（1000 ms 超时）
        SDK-->>PB: FrameSet
        PB-->>QS: frames
        QS->>QS: frames.get_color_frame()，get_depth_frame()
        QS->>UT: frame_to_bgr_image(color_frame)
        QS->>QS: depth get_data → np.frombuffer(uint16) × get_depth_scale → depth_mm
        QS->>QS: render_depth_3d(depth_mm)：Scharr 梯度 + COLORMAP_JET
        QS->>CV: cv2.imshow(combined)，cv2.waitKey(1)
    end
    QS->>PB: pipeline.stop()
    QS->>CV: destroyAllWindows()
```

图依据：orbbec/pyorbbecsdk@68cdfa1，读过 `README.md`、`examples/quick_start.py`、`examples/utils.py`（部分）、`src/pyorbbecsdk/pipeline.cpp`（部分，start / stop / wait_for_frames 绑定）、`src/pyorbbecsdk/frame.cpp`（部分）；未运行代码。

## 参考来源

- [pyorbbecsdk 源码归档](../../sources/repos/pyorbbecsdk.md)（<https://github.com/orbbec/pyorbbecsdk>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 源码核对（2026-11-02）：orbbec/pyorbbecsdk@68cdfa1，读过 `README.md`、`examples/quick_start.py`、`examples/utils.py`（部分）、`src/pyorbbecsdk/pipeline.cpp`（部分）、`src/pyorbbecsdk/frame.cpp`（部分）；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [奥比中光 官方组织](https://github.com/orbbec)
