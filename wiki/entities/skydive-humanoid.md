---
type: entity
project_id: skydive-humanoid
project: https://shengqianchen.github.io/Skydive-Humanoid/
code: https://github.com/ShengqianChen/Skydive-Humanoid
status: complete
updated: 2026-12-26
tags: [casia, bigai, humanoid, tactile, whole-body-control, robot-use-agent]
summary: "Skydive-Humanoid 用网页呈现 G1 机载 RGB-D、本体状态与 Revo2Touch 指尖反馈，并通过 Anchor 1 和独立执行进程实现高层操控。"
original: ../../sources/repos/skydive-humanoid-2026-12-26.md
sources:
  - ../../sources/repos/skydive-humanoid-2026-12-26.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ./openai-skydive.md
  - ../methods/robot-agent-harness.md
  - ./paper-anchor-1.md
  - ./paper-supersonic.md
  - ../concepts/control-inference-frequency-decoupling.md
---

# Skydive-Humanoid：人形机器人机载视觉、状态与触觉驾驶舱

## 一句话定义

Skydive-Humanoid 用网页呈现 G1 机载 RGB-D、本体状态与 Revo2Touch 指尖反馈，并通过 Anchor 1 和独立执行进程实现高层操控。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| HUD | Head-Up Display | 本体数据可视化仪表 |
| DDS | Data Distribution Service | 机器人通信 |
| ZMQ | ZeroMQ | 进程间消息接口 |
| WBC | Whole-Body Control | 全身控制 |

## 核心信息

| 字段 | 内容 |
|---|---|
| 机构 | 中国科学院自动化研究所、北京通用人工智能研究院 |

## 为什么重要

让智能体看到手指是否接触物体，而不是把视频中的手合拢误当成功抓取。此外分离 Web 和电机写入进程，避免慢模型阻塞身体控制。

## 核心原理

离散高层动作通过控制台提交；Anchor 1 参考追踪与手部触觉控制各自处理反馈。机器人状态渲染成视觉 HUD，给 Skydive 检查回执。另有 H2+Sharpa 双臂仿真模块，不代表 G1 真机用同一硬件接口。

## 流程总览

```mermaid
flowchart TD
  A["Ego RGB-D、本体 HUD、触觉反馈"] --> B["Skydive GUI"]
  B --> C["Web 操作请求"]
  C --> D["本地机器人后端"]
  D --> E["Anchor 1 全身控制和手部反馈"]
  E --> F["G1 硬件"]
  F --> A
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant W as Web console
  participant S as server.py
  participant R as real_controller
  participant Z as anchor_zmq_bridge
  participant C as Anchor 1 C++
  W->>S: POST api/action
  S->>R: worker.call perform
  R->>Z: 高层姿态请求
  Z->>C: 本地消息
  C-->>Z: 本体反馈
  R-->>W: 动作与触觉回执
```

## 工程实践

G1 有 mock dry-run 与 MuJoCo 模式；优先对齐观测/关节顺序与接口，确认人类可独立接管。500 Hz DDS 写入不等于 Skydive 或 Anchor1 500 Hz 推理。官方 H2 GPU 仿真建议16GB以上，不应假定8GB显卡可运行。

## 局限与风险

未独立运行真机或模拟；视频属于作者演示，没有重复成功率。Safe Mode 的权限保护不构成防摔证明；官方动作服务与不同控制后端的抢占逻辑需分别验证。项目与 NUS DexSkydive 并非同一成果。

## 关联页面

- [全身运动跟踪](../methods/whole-body-motion-tracking.md)

- [OpenAI Skydive](./openai-skydive.md)
- [机器人智能体 Harness](../methods/robot-agent-harness.md)
- [Anchor 1](./paper-anchor-1.md)
- [SuperSONIC](./paper-supersonic.md)
- [控制与推理频率解耦](../concepts/control-inference-frequency-decoupling.md)

## 参考来源

- [原始资料归档](../../sources/repos/skydive-humanoid-2026-12-26.md)

## 推荐继续阅读

- [官方入口](https://shengqianchen.github.io/Skydive-Humanoid/)
- [官方真机演示](https://shengqianchen.github.io/Skydive-Humanoid/#real)
