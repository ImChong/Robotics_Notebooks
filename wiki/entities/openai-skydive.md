---
type: entity
project_id: openai-skydive
project: https://openai.com/index/meet-skydive/
status: complete
updated: 2026-12-31
tags: [openai, agentic-robotics, robot-use-agent, computer-use]
summary: "Skydive 是 ChatGPT 的流式计算机操作界面，机器人团队可让它观察网页仪表并调用现有控制器，而不是把它当作关节策略。"
original: ../../sources/blogs/openai-skydive-2026-12-26.md
sources:
  - ../../sources/blogs/openai-skydive-2026-12-26.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../concepts/robot-use-agent.md
  - ../methods/robot-agent-harness.md
  - ../concepts/control-inference-frequency-decoupling.md
  - ./paper-supersonic.md
  - ./paper-superservo.md
  - ./paper-dexskydive.md
  - ./paper-aerodive.md
  - ./skydive-humanoid.md
  - ./vbot-vpp-studio.md
  - ./tutor-intelligence-skydive.md
  - ./tuesday-labs-skydive.md
  - ./mossdive.md
---

# OpenAI Skydive：实时计算机使用与机器人界面

## 一句话定义

Skydive 是 ChatGPT 的流式计算机操作界面，机器人团队可让它观察网页仪表并调用现有控制器，而不是把它当作关节策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CUA | Computer Use Agent | 操作现有应用的智能体 |
| GUI | Graphical User Interface | 机器人的视觉操作界面 |
| RUA | Robot-Use Agent | 使用机器人执行接口的智能体 |

## 核心信息

| 字段 | 内容 |
|---|---|
| 机构 | 开放人工智能（OpenAI） |

## 为什么重要

把机器人暴露成观察与动作界面，可先测试通用模型的任务分解；关键在于本地执行器能否及时且可靠地处理动作。

## 核心原理

桌面视频和语音流进入模型，模型输出鼠标、键盘或文字动作；网页控制台解释动作，再由运动规划或已有策略执行。Skydive 并不直接观测所有关节或产生 PWM。不同项目使用离散步进、路点、技能或潜码，不宜混为一谈。

## 流程总览

```mermaid
flowchart TD
  A["用户目标与桌面视频"] --> B["流式计算机智能体"]
  B --> C["GUI 命令"]
  C --> D["既有机器人执行器"]
  D --> E["物理或仿真反馈"]
  E --> A
```

## 源码运行时序图

**不适用**：没有可供复现的官方运行入口。

## 工程实践

对照 OSWorld 2.1 的任务时间和机器人控制实验的站内时间戳，分别测模型响应、指令接纳、执行完成和反馈数据年龄。社区示例见下列独立项目。

## 局限与风险

桌面 benchmark 不是机器人成功率；官方产品不等于开源模型。独立策展目录数量动态变化，不能把 topic 总数或视频热度当成验证结果。未运行 Skydive。

## 关联页面

- [Mossdive（纸飞机）](mossdive.md)：同类全双工桌面应用，公开产品证据不构成同架构或同基准。

- [DexSkydive H2 双 Sharpa 仿真驾驶舱](project-dex-skydive-h2.md)：wxx7777 的独立软件项目，与 gulucaptain 的 WUJI 转笔论文并非同一成果。

- [具身智能体评测](../methods/embodied-agent-benchmarking.md)

- [Robot-Use Agent](../concepts/robot-use-agent.md)
- [机器人智能体 Harness](../methods/robot-agent-harness.md)
- [控制与推理频率解耦](../concepts/control-inference-frequency-decoupling.md)
- [SuperSONIC](./paper-supersonic.md)
- [SuperServo](./paper-superservo.md)
- [DexSkydive](./paper-dexskydive.md)
- [AeroDive](./paper-aerodive.md)
- [Skydive-Humanoid](./skydive-humanoid.md)
- [VBOT VPP Studio](./vbot-vpp-studio.md)
- [Tutor Intelligence 演示](./tutor-intelligence-skydive.md)
- [Tuesday Labs 演示](./tuesday-labs-skydive.md)

## 参考来源

- [原始资料归档](../../sources/blogs/openai-skydive-2026-12-26.md)

## 推荐继续阅读

- [官方入口](https://openai.com/index/meet-skydive/)
- [GitHub topic](https://github.com/topics/skydive)
- [官方安全说明](https://deploymentsafety.openai.com/gpt-6-1-terra/introducing-skydive)
