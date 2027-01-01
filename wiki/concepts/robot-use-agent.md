---
type: concept
tags: [agentic, robotics, planning, vla]
status: complete
updated: 2027-01-01
summary: "RUA（Robot-Use Agent）用任务和机器人反馈决定下一步，再经执行接口发出动作或调用技能。RUA 是系统里的决策角色，Harness 是执行框架，VLA 是可调用的策略类型。"
original:
  - ../../sources/papers/justrua-arxiv-2611-16009.md
  - ../../sources/papers/x_harness_arxiv_2611_34778.md
  - ../../sources/papers/pear_robot_use_rl_mit_2026.md
  - ../../sources/papers/fast-rua.md
sources:
  - ../../sources/papers/justrua-arxiv-2611-16009.md
  - ../../sources/papers/x_harness_arxiv_2611_34778.md
  - ../../sources/papers/pear_robot_use_rl_mit_2026.md
  - ../../sources/papers/fast-rua.md
related:
  - ../entities/paper-lento-1.md
  - ../methods/robot-agent-harness.md
  - ../methods/vla.md
  - ./llm-robotics-control-interfaces.md
  - ../methods/embodied-agent-benchmarking.md
---

# 机器人使用智能体（RUA） | Robot-Use Agent

## 一句话定义

机器人使用智能体根据任务、观测与执行结果，决定下一步机器人动作或工具调用，执行后再观察现场并继续决策。关键是**用物理反馈闭环推进任务**，而不是只生成一份任务计划。

## 英文缩写速查

| 缩写 | 英文全称 | 在这里指什么 |
| --- | --- | --- |
| RUA | Robot-Use Agent | 在执行过程中观察、决策和调用机器人能力的角色 |
| VLM | Vision-Language Model | 可作为智能体决策模型，读取图像与指令 |
| VLA | Vision-Language-Action Model | 将观测和指令映射为动作的策略 |
| IK | Inverse Kinematics | 把末端目标转换为可执行的关节配置 |

## 为什么重要

以「去厨房拿杯子」为例：找不到杯子可以换视角，够不到要调整站位，夹爪闭合后还要确认杯子确实离桌了。把这些决策和关节控制分开，能单独检查到底是模型判断错、工具理解错，还是动作没有产生预期效果。

## 核心原理

### 不同论文里的 RUA 不完全同义

- **狭义直控：** [JustRUA](../entities/paper-justrua-robot-use-agents.md) 特指不加机器人专用训练或中间 VLA 的模型，通过固定 harness 发末端目标；运动规划器仍负责把目标转成关节动作。
- **广义编排：** [X-Harness](../entities/paper-x-harness.md) 用 RUA 指能通过策略代码与工具指挥机器人的 VLM；冻结 VLA/WAM 可以是它调度的技能，不是 RUA 的反面。
- **后训练是另一条轴：** [PEAR](../entities/paper-pear-robot-use-rl.md) 在仿真中训练推理模型输出相对末端动作，仍使用本地 IK 与控制；[Fast-RUA](../entities/paper-fast-rua.md) 后训练模型以缩短离散工具决策。因而“是否训练过”和“输出动作还是调用技能”应分别描述。
- **原语可以分层：** [MobileRUA 原文](https://arxiv.org/abs/2612.14377v1) 用目标级原语做跨房导航与较长操作，用运动级原语调站位、躯干或末端。两层原语是该实现的设计，并非所有 RUA 的定义条件。

### RUA、Harness 与 VLA 怎么分

| 概念 | 主要职责 | 拿杯子的例子 |
| --- | --- | --- |
| RUA | 结合现场反馈决定接下来做什么 | 夹空了，重新看并决定再抓还是换站位 |
| [Robot Agent Harness](../methods/robot-agent-harness.md) | 组织观测、工具参数、执行状态、超时与恢复 | 检查请求是否过期、能否执行，回传结果 |
| [VLA](../methods/vla.md) | 从视觉和指令产生动作或动作块 | 接到“拿起杯子”后输出一段操作动作 |
| 本地规划与控制 | 把目标或动作变成受约束的执行 | 检查可达、跟踪轨迹并处理快环 |

```mermaid
flowchart LR
    Goal["任务指令"] --> Agent["RUA：选择下一步"]
    State["新观测与物理反馈"] --> Agent
    Agent --> Interface["执行接口：校验与调度"]
    Interface --> Skill["原语、规划器或 VLA 技能"]
    Skill --> Control["底层闭环控制"]
    Control --> World["环境变化"]
    World --> State
```

这是跨论文的概念图，不对应单一仓库的运行时序。

[Roz](../entities/paper-roz.md) 以受限程序和逐项工具授权实现无原生评分反馈的 RUA；区分可观测信息、独立裁判、请求/操作/控制步预算及只复核失败的成功率口径。

## 工程实践

1. **先写清接口。** 记录模型输出是代码、末端位姿、动作块还是技能名；对应的坐标系、单位、许可动作、超时和取消怎么处理。
2. **别用 API 返回代替物理成功。** 撤出后用图像或传感器核对抓取结果；评测记录首次失效、恢复成功率、人工介入次数和原生任务完成情况。
3. **分开量慢环与快环。** 以可执行请求为边界记观测、模型等待、首条指令和动作完成；同时给出端到端耗时和尾延迟，不把底层控制频率当作上层响应。
4. **用受控对照归因。** 对比模型时固定工具、预算、场景和初态；对比 Harness 时固定模型。按同协议测成功率和时延，而非直接比不同榜单的数字。

## 局限与风险

是否调用工具、使用多模态模型或采用两层控制，并不能自动证明任务级自主性、安全性或真机迁移。一套系统可能高效发指令却不能识别失败；可执行性、防碰撞与急停应在模型之外另行约束。RUA 不是统一训练算法，也不是标准认证等级。

## 关联页面

- [Galbot-RUA](../entities/galbot-rua.md) — 固定评测协议下的机器人智能体榜单条目；流式执行细节待原文。

- [Lento 1.0](../entities/paper-lento-1.md)：最小接口和纯仿真闭环后训练。

- [PyRUA-Coder 1.0](../entities/paper-pyrua-coder.md)：用带行间语义注释的 Python 闭环执行；区分模型轮次与真机整任务耗时。

- [Robot Agent Harness](../methods/robot-agent-harness.md) · [LLM 机器人控制接口](./llm-robotics-control-interfaces.md)
- [VLA](../methods/vla.md) · [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [Agentic Robotics 纵深](../../roadmap/depth-agentic-robotics.md)
- [具身大模型分类学选型闭环](../queries/embodied-fm-taxonomy-loop.md)

## 参考来源

- [JustRUA 原文归档](../../sources/papers/justrua-arxiv-2611-16009.md) · [X-Harness 原文归档](../../sources/papers/x_harness_arxiv_2611_34778.md)
- [PEAR 原文归档](../../sources/papers/pear_robot_use_rl_mit_2026.md) · [Fast-RUA 原文归档](../../sources/papers/fast-rua.md)

## 推荐继续阅读
- [ABC-Sim 机器人 VLM 后训练实录](../entities/abc-code-as-policy-post-training.md)：脚本教师、在线 RL 与自身成功轨迹的分阶段对照。

- [RUA 三个月演进项目地图](../overview/robot-use-agent-december-2026-map.md)：16 项主线及其前史、基准和工程项目的独立详情。

- [Agentic Robot 年度工程复盘](../entities/article-yusen-agentic-robot-evolution.md)：技能契约、上下文经验、快慢接管与部署评测；架构提案不是整机实测。

- [JustRUA 官方项目与对照回放](https://zefanw.github.io/JustRUA/)
- [X-Harness 官方项目与可交互研究结果](https://google-research.github.io/x-as-policies/)
- [MobileRUA 官方项目与演示](https://kaname-madoka18.github.io/mobilerua-page/)

### 近期工作（2026-12-16）

- [把自己的执行片段变成上下文示范](../entities/paper-self-shot-icl.md)
- [Dex-S0](../entities/paper-dex-s0.md) — 语义技能 token + 粗略腕部轨迹经局部腕部深度控制器修正为精细灵巧动作。
- [Dataset as Policy (DaP)](../entities/paper-dataset-as-policy.md) — 编码智能体检索并组合公开触觉示范接触片段完成未见灵巧任务。
