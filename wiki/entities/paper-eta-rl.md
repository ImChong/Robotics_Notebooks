---
type: entity
project_id: eta-rl
arxiv: "2612.45317"
project: https://openmoss.ai/OpenETA-RL/
code: https://github.com/OpenMOSS/OpenETA-RL
weights: https://huggingface.co/OpenMOSS-Team/ETA-RL-27B
tags: [paper, rua, rlvr, robot-agent, sim-to-real, manipulation]
status: complete
updated: 2026-12-30
summary: "Qwen3.8-27B 纯仿真 RLVR，通过透明控制栈、环境审计与异步多轮训练提升 RUA 泛化；438任务11.2%→79.3%，Franka 26/30、未见双PiPER 11/30。"
original: ../../sources/papers/eta_rl_arxiv_2612_45317.md
sources:
  - ../../sources/papers/eta_rl_arxiv_2612_45317.md
related:
  - ./paper-eta0.md
  - ../methods/robot-agent-harness.md
  - ../methods/agentic-manipulation-policies.md
---

# η₀-RL：仿真可验证强化学习的通用机器人使用智能体

[论文](https://arxiv.org/abs/2612.45317) · [项目页](https://openmoss.ai/OpenETA-RL/) · [代码](https://github.com/OpenMOSS/OpenETA-RL) · [模型](https://huggingface.co/OpenMOSS-Team/ETA-RL-27B) · [DSpine](https://huggingface.co/OpenMOSS-Team/ETA-RL-27B-DSpine)

## 一句话定义

让通用模型在可读取机器人模型和传感器的隔离编程环境中自主规划、写程序、控制、观察和纠错，以仿真中可验证的结果做强化学习。区别于前作 ETA0 的离线 SFT，此处不需要人类示范。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RUA | Robot-Use Agent | 机器人使用智能体 |
| RLVR | Reinforcement Learning with Verifiable Rewards | 可验证奖励强化学习 |
| OSC | Operational Space Control | 操作空间控制 |
| TIS | Truncated Importance Sampling | 截断重要性采样 |
| MCP | Model Context Protocol | 工具调用接口 |

## 为什么重要

VLA 的直接动作回归与 RUA 的机器人使用能力是不同的系统设计。此处有明确的控制模式切换与源码可读接口；尤其在被卡住时，智能体可以用反馈判断原因，而不必把所有行为压缩成固定动作头。

## 核心机制

1. 机器人工作区只暴露四个状态化 MCP 操作：observe、set_controller、execute、submit。机器人模型、标定、日志、运动学等非特权信息可读；仿真物体真值与评估进程隔离。
2. 默认 OSC 末端运动，按需使用关节 PD、IK-PD、cuRobo 或自定义控制。100Hz 为仿真实时控制/遥测接口，不是语言模型推理频率。
3. 入池前与训练中，编码智能体检查任务描述、验证器和物理缺陷，并修改课程；186任务、五种 harness、约51万有效轨迹、436更新。
4. 异步 vLLM rollout，64组×8同任务/接口/推理级别配对，每次512轨迹、滞后最多4更新；过滤纯成败组。通过者才做预算长度惩罚、缺陷轮次重分配优势；Dr.GRPO 均值中心化、TIS上限2、top32 score centering 用于异步优化；训练中有一次回滚。

```mermaid
flowchart LR
  A["Qwen3.8-27B 编程"] --> B["MCP 与 SDK"]
  B --> C["控制器与仿真"]
  C --> D["传感及遥测文件"]
  D --> A
  C --> V["确定性验收"]
  V --> R["异步 RLVR 更新"]
  R --> A
  V --> E["任务与物理审计"]
  E --> C
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant H as Coding harness
  participant M as Clean MCP
  participant B as ControlV1 backend
  participant V as Verifier
  participant R as RL core
  H->>M: observe
  M->>B: capture and log
  B-->>H: workspace sensor files
  H->>M: set_controller / execute
  M->>B: controller and trajectory
  B-->>H: execution outcome
  H->>M: submit
  M->>V: offline episode verdict
  V->>R: reward and infra flag
  R->>R: group advantage and PEAR loss
```

## 评测与对比

| 设置 | 指标 |
|---|---:|
| 438任务 原始指令 | 68.2% |
| 审核指令、隐藏验收标准 | 79.7% |
| 审核+验收标准（默认） | 79.3%（Base 11.2%） |
| LIBERO40 / LIBERO-Pro200 默认 | 87.0% / 82.2% |
| RoboCasa47 / RoboTwin50 默认 | 60.9% / 66.0% |
| 未见 VLABench | 76.0%（Base 24.0%） |
| Franka 真机3任务 | 26/30 |
| 未见双PiPER 真机3任务 | 11/30 |

每项真机10次，Franka 10/10、10/10、6/10，双PiPER 7/10、2/10、2/10；后者汉诺塔与旋瓶盖提示含任务阶段。训练186任务，评测491任务中308未见；438非全部未见。5 harness分别分配不同任务，不能直接比较它们的优劣。

## 工程实践

公开 Apache-2.0 模型54.71GB和 DSpine 4.05GB；代码提供评测、训练核心、FR3 1kHz NUC 与 PC2视觉/MCP真实机器人栈。源码 reward 模块区分基础设施错误（-999）与有效失败（0），多区域擦拭另可计部分奖励；准确率仍二值。112 Python AST 和5条原始奖励函数断言通过，冻结清单438/72项已核对。没有运行模型、仿真或真机，不代表复现报告成绩。

## 局限与风险

报告作者自测；Raw 与默认协议分开，模型保留 read-only 验收标准的效应不能直接解释为原始任务泛化。机器人动作的实时控制环与高层模型推理周期不同；真机验证样本小且部分依赖明确任务提示；碰撞/力限位不是形式化安全保证，软件防护不替代硬件急停。完整 rollout 数据及原始集群训练未确认公开。

## 论文结论

纯仿真 RLVR 可以强化通用模型的物理自诊断与跨本体操作，但精细接触任务仍受感知和闭环控制质量约束。

## 关联页面

- [ETA0（离线 SFT 前作）](./paper-eta0.md)
- [机器人 Agent Harness](../methods/robot-agent-harness.md)
- [智能体操作策略](../methods/agentic-manipulation-policies.md)

## 参考来源

- [原文全文、协议、源码核对记录](../../sources/papers/eta_rl_arxiv_2612_45317.md)

## 推荐继续阅读

对比前作 ETA0 与本工作的训练数据、动作接口、评测口径，避免把不同模型和真实实验混为一谈。
