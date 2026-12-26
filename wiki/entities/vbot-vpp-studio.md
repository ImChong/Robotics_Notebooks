---
type: entity
project_id: vbot-vpp-studio
project: https://www.vbot.cn/Detail
code: https://github.com/VitaDynamics/vbot-vpp-studio
status: complete
updated: 2026-12-26
tags: [quadruped, robot-use-agent, navigation]
summary: "维他动力在 VPP 开发工坊内提供可仿真和真机接入的 Skydive 驾驶舱，通过机载感知、受限离散操作和本地控制执行任务。"
original: ../../sources/repos/vbot-vpp-studio-2026-12-26.md
sources:
  - ../../sources/repos/vbot-vpp-studio-2026-12-26.md
related:
  - ./openai-skydive.md
  - ../methods/robot-agent-harness.md
  - ../methods/robot-navigation-workflow.md
---

# VBOT VPP Studio：Skydive 四足机器人网页驾驶舱

## 一句话定义

维他动力在 VPP 开发工坊内提供可仿真和真机接入的 Skydive 驾驶舱，通过机载感知、受限离散操作和本地控制执行任务。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VPP | VPP（官方产品缩写，未核实全称） | 机器人应用开发工坊 |
| BEV | Bird’s-Eye View | 鸟瞰感知图 |
| MSE | Media Source Extensions | 浏览器视频播放接口 |
| SSE | Server-Sent Events | 服务端状态推送 |

## 为什么重要

把低频桌面动作与机器人本地感知/执行解耦可减少对网络抖动的依赖，也便于将仿真测试先于实体部署。

## 核心原理

前端显示第一视角视频、雷达、检测框与动作回执；设备进程根据 step 指令办理短时遥控、停止和动作。前向防碰撞逻辑只检查有效的前方距离，不能证明没有障碍、可安全停止或适用所有环境。

## 流程总览

```mermaid
flowchart TD
  A["Skydive 读视觉与状态"] --> B["网页离散命令"]
  B --> C["设备 HTTP 服务"]
  C --> D["CockpitController 本地执行"]
  E["PerceptionHub RGB-D 与 BEV"] --> D
  D --> F["VPP Teleop"]
  F --> E
  E --> A
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant W as web/app.js
  participant H as device/main.py
  participant C as CockpitController
  participant P as PerceptionHub
  participant T as VPP Teleop
  W->>H: POST api/move
  H->>C: execute_move
  C->>P: front_clearance_m
  C->>T: 受限动作与停止
  T-->>C: 状态回执
  H-->>W: SSE 与视频
```

## 工程实践

从官方 VPP 本地 simulator 与 test-app 入手，核对 30 fps 是画面率，不是控制策略频率。SDK、硬件型号与授权需另行核对。

## 局限与风险

本地障碍检查并非安全认证；视频不是多场景避障测评。未取得作者实机统计数据，未复现。用户原官网域名不可达，已改用官方 vbot.cn 和 VitaDynamics 仓库。

## 关联页面

- [OpenAI Skydive](./openai-skydive.md)
- [机器人智能体 Harness](../methods/robot-agent-harness.md)
- [机器人导航流程](../methods/robot-navigation-workflow.md)

## 参考来源

- [原始资料归档](../../sources/repos/vbot-vpp-studio-2026-12-26.md)

## 推荐继续阅读

- [官方入口](https://www.vbot.cn/Detail)
- [官方 VPP 文档](https://github.com/VitaDynamics/vbot-vpp-studio/blob/main/docs/tutorials/skydive-teleop-cockpit.zh-CN.md)
