---
type: entity
tags: [robotics, sensor, agent-skill, open-source]
status: complete
updated: 2026-12-01
project_id: agent-home-robot-hub
project: https://ianhequn.github.io/agent-home-robot-hub/skills/sensor-onboarding/
code: https://github.com/ianhequn/agent-home-robot-hub
original:
  - ../../sources/repos/agent-home-robot-hub.md
  - ../../sources/sites/agent-home-robot-hub-sensor-onboarding.md
sources:
  - ../../sources/repos/agent-home-robot-hub.md
  - ../../sources/sites/agent-home-robot-hub-sensor-onboarding.md
related:
  - ../methods/robot-sensor-integration.md
  - ../methods/agent-skill-packaging.md
summary: "以可导入的 Skill 和 Python CLI 核查录制的传感器元数据，保留时钟域、坐标系、单位、标定版本与设备状态的接入证据。"
---

# Agent Home Robot Hub · 机器人传感器接入与反馈校验

*Robot Sensor Onboarding and Feedback Validation*

## 一句话定义

Agent Home Robot Hub 的 Core Edition 将传感器接入流程封装为 `sensor-onboarding` Skill，并用独立的 Python 检查器审核录制的观测元数据。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| JSONL | JSON Lines | 每行保存一条观测元数据 |
| IMU | Inertial Measurement Unit | 契约支持的惯性观测类型标签 |
| CLI | Command-Line Interface | 反馈校验器可独立从命令行运行 |

## 为什么重要

收到一帧点云不代表已知道它的采样时间、参考坐标系或标定版本。把这些信息写成可校验契约，有助于防止将通信正常、元数据通过和物理标定准确混为一谈。

## 核心机制

契约 `0.1` 将采样与接收时间分开记录，要求标记对应时钟域。仅在时钟域一致时计算采样到接收的延迟；同时检查同一传感器的时间次序、可选的采样间隔上限、期望坐标系和单位，以及设备状态。检查器输出结构化 JSON 问题清单；标定 ID 只说明元数据记录了某份标定，不保证标定正确。

```mermaid
flowchart LR
  A["盘点设备与信号约定"] --> B["导出 JSONL 观测元数据"]
  B --> C["检查时钟域、时间次序、坐标系与单位"]
  C --> D["保存 JSON 报告"]
  D --> E["独立核对实物方向、距离与标定"]
  E --> F["留存接入证据与未验证项"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant U as 操作者
  participant C as feedback_harness/__main__.py
  participant V as validator.py
  participant F as JSONL 文件
  U->>C: python -m feedback_harness validate
  C->>V: validate_jsonl 和阈值参数
  V->>F: 读取逐行观测记录
  V-->>C: 报告与校验结果
  C-->>U: 输出 JSON 和退出码
```

## 工程实践

安装 Skill 后，另从仓库根目录运行检查器。按官方命令复核合成雷达样例时，3 条记录全部通过，4 个单元测试通过。接入真机时，应使用已知方向或距离复核轴向和物理量；遇到时钟域不一致应先确认同步或转换方式，不能只改字段使其通过。

## 局限与风险

现版只读 JSONL 元数据，不解析原始点云或图像，不发送运动指令。识别 LaserScan、IMU、RGB、里程计和关节状态标签不代表已有对应驱动。ROS 2 桥接、bag 导出、TF 查询和真机验证尚未在本版本发布；跨客户端安装也不等于自动触发已经实测。

## 关联页面

- [机器人传感器接口与集成](../methods/robot-sensor-integration.md)：实际设备的时钟、坐标系与标定核验。
- [智能体技能封装](../methods/agent-skill-packaging.md)：可移植工作流与命令行实现的分工。

## 参考来源

- [官方项目页归档](../../sources/sites/agent-home-robot-hub-sensor-onboarding.md)
- [官方源码与技术文档归档](../../sources/repos/agent-home-robot-hub.md)

## 推荐继续阅读

- [观测契约](https://github.com/ianhequn/agent-home-robot-hub/blob/317ba1f4df54d88b0ba0bc96931352c52a0c4afe/skills/sensor-onboarding/references/observation-contract.md)：核对字段约束，以及哪些检查必须转到实物上做。
