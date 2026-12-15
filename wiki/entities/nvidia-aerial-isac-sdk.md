---
type: entity
project_id: nvidia-aerial-isac-sdk
tags: [repo, tool, sensing, radar]
repository_owner: NVIDIA
status: complete
updated: 2026-12-15
summary: "NVIDIA AI Aerial 下的 5G/6G 通信感知一体化开发包，用终端参考信号开展离线感知研究和基站实时应用验证。"
code: https://github.com/NVIDIA/aerial-isac-sdk
project: https://nvidia.github.io/aerial-isac-sdk/
sources:
  - ../../sources/repos/nvidia-aerial-isac-sdk.md
original:
  - ../../sources/repos/nvidia-aerial-isac-sdk.md
related:
  - ../methods/robot-sensor-integration.md
  - ../methods/robot-state-estimation-workflow.md
  - ../concepts/sensor-fusion.md
---

# NVIDIA Aerial ISAC SDK：蜂窝通信感知一体化 | NVIDIA Aerial ISAC SDK: Integrated Sensing and Communication

## 一句话定义

Aerial ISAC SDK 是 NVIDIA AI Aerial 的感知开发包，用 5G 参考信号的反射做检测与跟踪实验，同时保留网络原本的通信作用。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| ISAC | Integrated Sensing and Communication | 通信感知一体化 |
| SRS | Sounding Reference Signal | 蜂窝终端发出的上行探测参考信号 |
| UE | User Equipment | 手机或试验所用通信终端 |
| I/Q | In-phase and Quadrature | 无线采样的同相和正交分量 |
| dApp | Distributed Application | 在 Aerial 框架上处理基站数据的应用 |

## 为什么重要

普通相机需要视野和光照，这条路线研究能否复用已存在的无线基础设施提供互补观测。它不意味着手机自己能输出周边物体地图，也不依赖行人自行携带定位终端。

## 核心原理

在多站感知布置中，发射 UE 和接收基站不在同一位置。SDK 利用接收参考信号估计无线信道并压制静态杂波，生成距离–多普勒图，检测模块和跟踪模块再处理不同链路的观测。公开视频用于对照，而不是这条无线链的必需输入。

```mermaid
flowchart LR
  A["实验终端发射参考信号"] --> B["基站接收 I/Q"]
  B --> C["距离与多普勒观测"]
  C --> D["检测和跨链路跟踪"]
  V["同步视频参考"] --> E["对照评测"]
  D --> E
```

## 源码运行时序图

静态核对的是离线 CLI；两条子命令分别运行，不是一次 CLI 自动接续，也不等同实时 dApp。

```mermaid
sequenceDiagram
  participant U as 离线实验操作者
  participant C as aerial-isac CLI
  participant D as measured detection
  participant T as tracking
  U->>C: 选择 detect-measured
  C->>D: 分发至测量捕获检测入口
  D-->>U: 返回检测结果
  U->>C: 另行选择 track
  C->>T: 分发至跨链路跟踪入口
```

## 工程实践

按三种口径看结果：Sionna RT 合成场景、采集数据的离线回放、在线 dApp 或实验室实时回放。官方仓列已验证 GH200 和 DGX Spark（GB10），不代表任意 GPU、任意基站或任意商用部署均有同样表现。SDK 代码为 Apache-2.0；配套 SRS 数据卡标 CC BY 4.0。

## 局限与风险

截图与官方仓的 Scene B / run 004 行人示例相符。无线轨迹和同步视频的差值不是独立测量的真值误差，也不能推广成所有场景的定位精度。实际数据采集与行人观测应在授权、知情的实验场地完成。本次未下载数据或运行。

## 关联页面

- [机器人传感器集成](../methods/robot-sensor-integration.md)
- [机器人状态估计流程](../methods/robot-state-estimation-workflow.md)
- [传感器融合](../concepts/sensor-fusion.md)

## 参考来源

- [官方仓与技术资料核对](../../sources/repos/nvidia-aerial-isac-sdk.md)

## 推荐继续阅读

- [NVIDIA 技术发布](https://developer.nvidia.com/blog/nvidia-aerial-sense-unlocking-high-fidelity-sensing-in-cellular-networks/)
- [公开 SRS I/Q 数据与视频对照说明](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq)
