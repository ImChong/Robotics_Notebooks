---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../methods/robotic-manipulation-systems.md
  - ../tasks/manipulation.md
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/agillink_omnihand_sdk.md
summary: "AGILINK OmniHand SDK 按手型和主机平台发布原生接口、Python 示例、运动学工具与 Linux ROS 2 适配资料。"
institutions:
  - agibot
original:
  - ../../sources/repos/agillink_omnihand_sdk.md
---

# 智元灵巧手平台绑定：AGILINK OmniHand SDK

## 一句话定义

AGILINK OmniHand SDK 按手型和主机平台发布原生接口、Python 示例、运动学工具与 Linux ROS 2 适配资料。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| API | Application Programming Interface | 给外部程序提供的调用接口 |
| ROS | Robot Operating System | 常见机器人中间件；不假设本项目必然依赖 |
| SDK | Software Development Kit | 设备接口与示例 |

## 为什么重要

机械手版本、总线后端和软件架构必须一起选定；离线运动学不意味着已建立设备连接。

## 核心原理

Linux x64 的 OmniHand 3 Lite Python 示例按所选后端调用 PCAN、HCAN、SocketCAN 或 ZLGCAN 构造接口，随后读取厂商信息和关节位置。API 文档另列不依赖实机连接的运动学计算。

## 源码运行时序图

以下为[固定提交](https://github.com/AgibotTech/agillink_omnihand_sdk/tree/e64fb0ea4dd159caa51f9fc4c360339972c93d22)中相关示例或公开接口的静态调用关系。

```mermaid
sequenceDiagram
    participant A as Python 示例
    participant B as OmniHand 3 Lite 接口
    participant C as 选定 CAN 后端
    A->>B: 按平台构造接口
    B->>C: 经选定适配器与设备通信
    C-->>A: 返回厂商信息和关节观测
```

## 工程实践

先对照平台、手型及 Python ABI；使用实际硬件前，把离线求解、设备查询与会触发运动的演示分开验证。

## 局限与风险

- 示例包含执行手势动作，不是纯只读探测；已发布驱动绑定不意味所有二进制内部与固件均可审计。
- README 声明 Mulan PSL v2；固定快照未见单独根目录许可证文件，不能推断第三方预编译库承接相同条款。
- 本次只静态核对公开文档、许可和源码，未运行 SDK、连接硬件或验证调用时延。

## 关联页面

- [机器人操作系统](../methods/robotic-manipulation-systems.md)
- [机器人操作](../tasks/manipulation.md)
- [国内具身智能开源全景](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)

## 参考来源

- [固定源码与一手核对范围](../../sources/repos/agillink_omnihand_sdk.md)
- [官方项目仓库](https://github.com/AgibotTech/agillink_omnihand_sdk)

## 推荐继续阅读

- [固定版本的主要入口](https://github.com/AgibotTech/agillink_omnihand_sdk/blob/e64fb0ea4dd159caa51f9fc4c360339972c93d22/linux/x64/python/demo/omnihand_3_lite/demo_canfd_serial.py)
