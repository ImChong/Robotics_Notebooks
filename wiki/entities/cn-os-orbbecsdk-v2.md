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
  - ../../sources/repos/orbbecsdk_v2.md
original:
  - ../../sources/repos/orbbecsdk_v2.md
summary: "奥比中光 开源项目 OrbbecSDK_v2（SDK/驱动）：提供奥比中光RGB-D相机底层SDK，为机器人感知、标定和数据采集读取图像与深度流。…"
institutions:
  - orbbec
---

# OrbbecSDK v2｜奥比中光 RGB-D 相机 C++ SDK

## 一句话定义

公开 C/C++ SDK 将传感器输出组织为帧流和帧集。C++ quick start 调用 `ob::Pipeline` 启动、等待帧集，再交给 OpenCV 窗口显示。

## 英文缩写速查

SDK（Software Development Kit）：软件开发工具包。

## 为什么重要

在把硬件引入系统之前，先用厂商示例区分设备端、接口端和应用端的问题。

## 核心原理

固定版本下的接口行为应与输入、输出及实际验证范围一起阅读。

## 工程实践

先用默认 profile 确认连接与帧集，再显式固定分辨率、帧率与流配置；检查等待超时，不要把无帧误记为零深度。

## 局限与风险

显示窗口是采集冒烟测试，不验证 RGB–深度配准、设备时钟或机械臂外参。 本次为源码静态核对，未运行仿真或连接实机。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人传感器接口与集成](../methods/robot-sensor-integration.md)：对照相关方法与适用场景。
- [机器人视觉感知流程](../methods/robot-visual-perception.md)：对照相关方法与适用场景。

## 源码运行时序图

入口：编译 `examples/0.basic.quick_start` 后运行其生成的 `quick_start` 可执行文件。本图只覆盖示例程序对 C++ SDK 公开接口的调用，不涉及设备内部。

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户
    participant QS as quick_start.cpp（main）
    participant P as ob::Pipeline（SDK 公开接口）
    participant W as ob_smpl::CVWindow（examples/utils/utils_opencv.cpp）
    U->>QS: 运行 quick_start
    QS->>P: ob::Pipeline pipe
    QS->>P: pipe.start()（默认配置，可由 *SDKConfig.xml 修改）
    Note over P: 本图不展开设备和 SDK 内部
    QS->>W: CVWindow win("QuickStart", 1280, 720, ARRANGE_ONE_ROW)
    loop while win.run() 为真
        W->>W: run()：cv::imshow，cv::waitKey(1)
        QS->>P: pipe.waitForFrameset()（默认超时 1000ms）
        P-->>QS: frameSet
        QS->>W: win.pushFramesToView(frameSet)
    end
    QS->>P: pipe.stop()
```

图依据：orbbec/OrbbecSDK_v2@f5d5993，读过 `README.md`、`examples/0.basic.quick_start/quick_start.cpp`、`examples/utils/utils_opencv.cpp`（部分，`CVWindow::run` 一带）；未运行代码。

## 参考来源

- [OrbbecSDK_v2 源码归档](../../sources/repos/orbbecsdk_v2.md)（<https://github.com/orbbec/OrbbecSDK_v2>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 源码核对（2026-11-02）：orbbec/OrbbecSDK_v2@f5d5993，读过 `README.md`、`examples/0.basic.quick_start/quick_start.cpp`、`examples/utils/utils_opencv.cpp`（部分）；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [奥比中光 官方组织](https://github.com/orbbec)
