---
type: entity
project_id: xiao-robot-lab
code: https://github.com/AYproject/XIAO-Robot-Lab
repository_owner: AYproject
tags: [repo, mobile-robot, embodied-agent, ble, esp32, voice-interaction]
status: complete
updated: 2026-12-28
summary: "把安卓手机的对话、轻量视觉和技能计划与 ESP32-S3 底盘分离，使用本地规则、技能校验、BLE 回执与租约管理。"
original: ../../sources/repos/xiao-robot-lab.md
sources:
  - ../../sources/repos/xiao-robot-lab.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/robot-sensor-integration.md
---

# XIAO Robot Lab（Spark）：旧安卓手机与 BLE 机器人底盘

## 一句话定义

用旧安卓手机承担视觉、语音和意图规划，把有边界的动作请求交给双轮底盘和两个舵机执行。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| BLE | Bluetooth Low Energy | 手机到车端的通信 |
| GATT | Generic Attribute Profile | BLE 服务读写和通知 |
| VAD | Voice Activity Detection | 语音活动检测 |
| IMU | Inertial Measurement Unit | 底盘惯性传感 |
| ASR | Automatic Speech Recognition | 语音转文字 |

## 为什么重要

高层云模型不直接控制 motor PWM，受限技能与反馈回执可以降低错误动作风险。局部控制、通信租约与用户停止比单纯提示词承诺更易验收。

## 核心机制

- XIAO ESP32-S3 Plus 双轮差速平台、编码器、IMU、双臂舵机；Android 8+，CameraX 与离线 FaceDetector，语音可选系统 TTS 或 Seed ASR/TTS 服务。多模态网关读取图像与本体/能力状态，输出小计划；本地指令可绕过云模型。
- `SkillPlan.validatePlan` 最大 8 步；五类数据结构（前进、后退、旋转、双臂姿态、预设），含 7 个预设名合计 11 种技能。移动 50–1000 mm、旋转 5–180°、手臂 0–180°、100–2500 ms，并校验 DM/TD/AP 能力。固件运动参数范围比技能校验宽。
- `StickyRobotClient.runPlan` 在每步终态 F code=0 后推进下一步；K 是受理而非完成，F/E 是终态/拒绝。移动/转向带 250 ms 心跳、固件租约 1200 ms；直接驱动心跳 120 ms、lease 450 ms。固件 watchdog 25 ms 检查租约、动作状态与超时。
- 本地 STOP 增加 epoch 取消陈旧计划，清空待发送命令并优先排队 S 帧，2400 ms 未确认就断连；不能保证蓝牙消息即时送达。固件 STOP 绕过忙/序号拒绝，断连取消运动。

```mermaid
flowchart LR
  U["触屏 / 语音 / 相机"] --> A["安卓 UI 与本地路由"]
  A --> B["可选云端 LLM / VLM"]
  B --> C["结构化计划与能力校验"]
  A --> C
  C --> D["BLE GATT 有序执行"]
  A -->|本地 STOP| D
  D --> E["ESP32 固件 / PID / 编码器"]
  E -->|受理和终态| D
  D --> A
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant U as XiaoApp.planCommand
  participant G as OpenAiGateway
  participant C as StickyRobotClient
  participant F as sticky_remote_write
  U->>G: planWithOpenAiGateway 或本地解析
  G-->>U: PlanResult
  U->>C: runPlan 与 validatePlan
  C->>F: M / T / G / A 帧
  F-->>C: K 受理
  C-->>U: accepted callback
  F-->>C: F / E 终态
  C-->>U: PlanExecutionReport
  opt 用户停止
    U->>C: stop
    C->>F: S 优先写入
    F-->>C: F 或 E
  end
```

## 工程实践

仓库包括 Android app 和 ESP-IDF 固件，README 列出 APK/固件发布物、Android Studio/SDK35、ESP-IDF 6.0.2。真实执行应检查 firmware profile/方向、租约超时、断连与动作回执。原协议 C 头的 CPU 断言已运行成功，未构建/刷写/实机运行。正常计划的 accepted callback 与最终计划报告分开；本地停止 UI 文字和某些语音可能先于车端确认，须以 F/E 和实测停稳为准。

## 局限与风险

APK 和固件尚未独立验证；云模型、语音接口可能需要密钥和费用。公开动作演示不等于机械臂自主取物，README 螺丝刀递送为固定步骤编排。手机内唤醒词仅在活跃 ASR 会话，24h 离线唤醒列在 roadmap。真实安全仍需独立物理急停与通信延迟测量；本项目没有提供形式化安全保证。

## 关联页面

- [机器人智能体 Harness](../methods/robot-agent-harness.md)
- [机器人传感器集成](../methods/robot-sensor-integration.md)
- [纵深路线](../../roadmap/depth-agentic-robotics.md)：对照低成本 BLE 平台的受限技能、K 受理、F 终态与本地停止

## 参考来源

- [官方固定提交原文与源码索引](../../sources/repos/xiao-robot-lab.md)

## 推荐继续阅读

- [官方仓库](https://github.com/AYproject/XIAO-Robot-Lab)
