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
  - ../../sources/repos/fourier_dexhand_sdk.md
original:
  - ../../sources/repos/fourier_dexhand_sdk.md
summary: "傅利叶智能 开源项目 fourier_dexhand_sdk（SDK/驱动）：官方 SDK：真机控制与状态读取的统一接入层…"
institutions:
  - fourier
---

# Fourier DexHand SDK｜傅利叶灵巧手开发接口

## 一句话定义

公开 C++/Python 示例通过厂商客户端接口向灵巧手发送动作；C++ 头文件提供可调用方法，未公开的内部传输与时序不能从声明反推。

## 英文缩写速查

SDK（Software Development Kit）：软件开发工具包。

## 为什么重要

在把硬件引入系统之前，先用厂商示例区分设备端、接口端和应用端的问题。

## 核心原理

固定版本下的接口行为应与输入、输出及实际验证范围一起阅读。

## 工程实践

先核对设备和网络配置，区分设置控制目标、读取状态以及测得真实位置。使用低速、有限幅度和可监控的试验，记录实际关节顺序及量纲。

## 局限与风险

仅核对公开示例和头文件，未验证私有通信格式或硬件执行精度。 本次为源码静态核对，未运行仿真或连接实机。

## 源码运行时序图

入口：公开 C++ 和 Python 示例（源码快照 `e8e831c`）。只画调用边界，不推断通信内部。

```mermaid
sequenceDiagram
    participant U as 用户
    participant D as Demo
    participant H as DexHand SDK 接口
    U->>D: 运行对应语言的 Demo
    D->>H: 初始化设备客户端
    D->>H: 发送示例动作目标
    H-->>D: 返回接口结果
```

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解命令、状态与执行接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照 SDK、通信与驱动接入。

## 参考来源

- [fourier_dexhand_sdk 源码归档](../../sources/repos/fourier_dexhand_sdk.md)（<https://github.com/FFTAI/fourier_dexhand_sdk>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 源码核对（2026-11-02）：FFTAI/fourier_dexhand_sdk@e8e831c，读过 README.md、example/cpp/fourier_dexhand_sdk_demo.cpp、example/cpp/CMakeLists.txt、example/cpp/include/dexhand.h、hand/fhand.h、hand/fourierdexhand/basehand.h、handprotocol.h、example/python/fourier_dexhand_sdk_demo.py；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [傅利叶智能 官方组织](https://github.com/FFTAI)
