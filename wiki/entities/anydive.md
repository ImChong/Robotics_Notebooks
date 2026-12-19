---
type: entity
project_id: anydive
project: https://github.com/jd-opensource/AnyDive
code: https://github.com/jd-opensource/AnyDive
status: complete
updated: 2026-12-19
tags: [robotics, robot-agent-harness, humanoid-voice-interaction]
summary: "把语音交互、模型会话与动作适配分开，让用户能在执行中改变指令。"
original: ../../sources/repos/anydive.md
sources:
  - ../../sources/repos/anydive.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/humanoid-voice-interaction.md
---

# AnyDive：可打断的跨设备语音代理 / AnyDive: Interruptible Voice Agents across Devices

## 一句话定义

把语音交互、模型会话与动作适配分开，让用户能在执行中改变指令。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| RUA | Robot-Use Agent | 通过接口观察并操作机器人的代理 |

## 为什么重要

中途改口和重新发一条任务不同：如果上一轮动作还在排队，就可能继续执行旧目标。这里值得验证的是新指令、旧结果失效、执行器停止各发生在什么时候。

## 方法与核心原理

浏览器控制台提供场景画面与输入。LIBERO 和 RoboDojo 共用 tabletop console，但适配器和仿真宿主不同；ROSWorld 将虚拟机画面放进仿真场景，机械臂操作虚拟鼠标键盘。

```mermaid
flowchart TD
  N0["语音或文本"] --> N1
  N1["在线会话与场景状态"] --> N2
  N2["仿真动作适配器"] --> N3
  N3["新画面与中断反馈"]
```

## 评测与对比

README 的 LIBERO 示例要求执行途中说「停在物体上方，先别抓」，用腕部画面观察停在哪里；这是演示规程，不是测出的取消时延。

## 工程实践

下面是公开入口的静态调用顺序，不是运行结果。

```mermaid
flowchart TD
  N0["场景帧进入流循环"] --> N1
  N1["检查帧与当前指令"] --> N2
  N2["协调器请求模型"] --> N3
  N3["提交当前轮结果"] --> N4
  N4["适配器输出动作"]
```

## 局限

LIBERO 可走 CPU/Mesa；RoboDojo 需要 NVIDIA GPU 与 Isaac Sim 5.1；ROSWorld 还需 RTX/Vulkan、QEMU 和外部场景资产。桌面端、手机端与机器人仿真不是同一套硬件验证。

## 关联

- [Robot Agent Harness](../methods/robot-agent-harness.md)
- [Humanoid Voice Interaction](../methods/humanoid-voice-interaction.md)


## 参考来源与继续阅读

- [作者原文](https://github.com/jd-opensource/AnyDive) · [核对记录](../../sources/repos/anydive.md)
- [固定版本的源码入口](https://github.com/jd-opensource/AnyDive/blob/e6c9c64167d2bded9086efecdc753cf6e1047db5/benchmarks/live/server.py)（静态核对，未执行）
