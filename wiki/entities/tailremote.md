---
type: entity
project_id: lewisorton-tailremote
project: https://tailremote.com/
code: https://github.com/LewisOrton/tailremote
repository_owner: LewisOrton
tags: [repo, remote-desktop, webrtc]
status: complete
updated: 2026-12-16
original:
  - ../../sources/repos/tailremote.md
sources:
  - ../../sources/repos/tailremote.md
related:
  - ../methods/robot-software-integration.md
  - ../tasks/teleoperation.md
summary: "TailRemote 在小型原生主机与浏览器之间通过 WebRTC 传输远程桌面，面向 Tailscale 私网或 LAN/VPN；不能替代机器人实时控制链路。"
---

# TailRemote：浏览器远程桌面 | Browser-based Remote Desktop

## 一句话定义

TailRemote 在被控端运行原生程序，浏览器负责显示桌面和回送键鼠输入。支持私有 Tailscale 网络和 LAN/VPN，连接端无需单独安装 TailRemote 查看器。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| WebRTC | Web Real-Time Communication | 浏览器会话、媒体及交互数据传输 |
| HEVC | High Efficiency Video Coding | H.265 视频编码；可用性取决于编码器与浏览器 |
| LAN | Local Area Network | 使用局域网访问的部署方式 |
| RTT | Round-Trip Time | 网络往返耗时，不等于输入到画面反馈的延迟 |

## 为什么重要

远程看日志和仿真界面需要的是桌面可用性，不是机器人电机控制时限。区分显示帧率、网络 RTT、媒体到达时间和键鼠到画面的实际响应，才能判断能否替代现有桌面访问方法。

## 核心机制

主机用系统接口捕获桌面并编码，浏览器通过信令协商 WebRTC；自动编码模式在相应条件下可降到 H.264。媒体和交互数据走协商后的连接。主机包体积是发行包大小，不等于运行时内存占用。

```mermaid
flowchart LR
    A["主机桌面"] --> B["系统采集和视频编码"]
    B --> C["WebRTC：Tailscale 或 LAN/VPN"]
    C --> D["浏览器解码和显示"]
    D -->|"键鼠输入"| C
    C -->|"回送输入"| A
```

## 工程实践

先按实际主机系统查支持：作者 README 列出 Apple Silicon macOS、Windows x64 以及 Omarchy（Arch Linux/Hyprland）。该列表不代表 Ubuntu 主机已有验证。LAN/VPN 模式用主机生成的访问令牌，作者明确不建议直接暴露到公网。在机器人环境中将桌面维护与遥控系统、安全停机分开。

下面只追踪浏览器端的会话建立，不把媒体测量当成控制延迟。

```mermaid
sequenceDiagram
    participant V as 浏览器查看器
    participant P as RTCPeerConnection
    participant H as TailRemote 主机
    V->>P: 配置接收轨道和编码偏好
    V->>P: setViewerOffer
    V->>H: POST /api/offer
    H-->>V: 会话 ID 与 SDP answer
    V->>P: setRemoteDescription
    H-->>P: 连接成功后发送媒体
    P-->>V: ontrack 交给查看器播放
```

## 局限

作者的 M3 Pro Release 测试中，TailRTC 和 libwebrtc 在同一接收端的 1440p120 HEVC 稳态 p99 分别为 11.7 ms 和 87.3 ms。包含全段时则为 33.4 ms 和 159.8 ms。两组是特定实验链路的统计，不是实际远程操作的输入到显示延迟，也不证明在所有产品与网络上最快。原创仓库 AGPL-3.0，本次静态核对未部署或测量。

## 关联页面

- [机器人软件集成](../methods/robot-software-integration.md)：将远程维护与实时控制职责分开。
- [遥操作](../tasks/teleoperation.md)：显示反馈不能代替本地控制守护、限位或急停。

## 参考来源

- [作者仓库](https://github.com/LewisOrton/tailremote) · [作者对比报告](https://tailremote.com/blog/fastest-remote-desktop-benchmark) · [固定源码归档](../../sources/repos/tailremote.md)

## 推荐继续阅读

先查主机系统限制和访问控制，再按自己的网络测量输入到显示的延迟。
