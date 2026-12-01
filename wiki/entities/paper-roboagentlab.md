---
type: entity
project_id: roboagentlab
status: complete
updated: 2026-12-01
tags: [paper, agentic, robot-agent-harness, manipulation, simulation]
arxiv: "2611.39431"
project: https://roboagentlab.github.io/
code: https://github.com/RoboAgentLab/RoboAgentLab
original:
  - ../../sources/papers/roboagentlab_arxiv_2611_39431.md
sources:
  - ../../sources/papers/roboagentlab_arxiv_2611_39431.md
  - ../../sources/sites/roboagentlab.md
  - ../../sources/repos/roboagentlab.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/agent-planning-feedback.md
  - ../tasks/manipulation.md
  - ./paper-roboharness-rl.md
summary: "RoboAgentLab 按智能体对机器人系统的职责划分执行、建设和演进三类角色，并以 Pi 扩展记录操作回合、记忆复用与软件修订。"
---

# RoboAgentLab：智能体机器人的三类角色与研究平台 / A Taxonomy and Open Research Platform for Agentic Robotics Across Acting, Building, and Evolving

## 一句话定义

RoboAgentLab 按智能体对机器人系统的职责划分执行、建设和演进三类角色，并以 Pi 扩展记录操作回合、记忆复用与软件修订。

## 英文缩写速查

| 缩写 | 英文全称 | 在本文中的含义 |
|---|---|---|
| LLM | Large Language Model | 可生成程序或选择工具的模型 |
| VLM | Vision-Language Model | 从视觉与文本观察决策 |
| RPC | Remote Procedure Call | 扩展与独立机器人或仿真服务通信 |
| SFT | Supervised Fine-Tuning | 平台可将教师会话转为训练样本 |

## 为什么重要

直接发动作、搭仿真和验证改版是不同工作：观测权限、可写对象、延迟预算和复用周期不同。用统一成功率衡量三者，会把准备成本或额外输入误认为策略能力。

## 核心机制与分类

| 角色 | 决策与产出 | 推荐审计项 |
|---|---|---|
| Actor（执行） | 选择行为、调用工具或生成程序以改变环境 | 观测时效、动作权限、任务结果与重试 |
| Infrastructure（建设） | 构建环境和数据，编排训练、评估与诊断 | 产物溯源、覆盖、成本和独立验证 |
| Evolver（演进） | 根据执行证据修订代码、技能、记忆或其他组件并保留有效更新 | 父版本、候选、接受条件与留出复测 |

角色可以共存。论文分别研究可获得的观测（从普通感知到工具与特权状态）和允许的执行接口（动作单元、工具、程序）；不能把可见信息变多当成纯规划改进。

```mermaid
flowchart LR
  B["建设：环境、数据与评估"] --> A["执行：动作、工具或代码"]
  A --> R["会话轨迹与独立任务判定"]
  R --> E["演进：诊断、候选修改与复测"]
  E -->|验证后保存| B
  E -->|合格的技能或记忆| A
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant P as Pi 会话
  participant X as ManiSkill 扩展
  participant S as 环境服务
  participant Log as 会话记录
  P->>X: 调用已注册的工具或程序
  alt 工具模式
    X->>S: move_delta
  else 代码模式
    X->>S: 用已注册原语运行程序
  end
  S-->>X: 返回观测和执行结果
  X-->>P: 更新状态并返回图像与回执
  P->>Log: 保留工具调用与结果
```

对应[固定源码归档](../../sources/repos/roboagentlab.md)中的 ManiSkill 分支；静态阅读，没有运行模型或模拟器。

## 实验与评测

论文 §6 在 Panda / ManiSkill 上以匹配初始状态比较工具编排与代码模式，拾取、推动、堆叠合计九个任务–种子组合，两个配置均完成。代码模式额外获得深度、相机标定和绝对位姿控制，所以只能把调用数、步数、token 和用时当作整套配置的诊断量，不能孤立归因于「写代码」。附录还有记忆写入与后续读取、根据读取失败修订提示并复测的样例。

## 与相关工作对比

[机器人 Harness²](./paper-harness2-robotic-2611-41846.md) 是专用技能构建算法；RoboAgentLab 是接口与证据框架。与用于训练工具策略的 [RoboHarness-RL](./paper-roboharness-rl.md) 相比，这里的小规模实验不用于证明跨机器人或同基准上的成功率领先。

## 工程实践

在 [Robot Agent Harness](../methods/robot-agent-harness.md) 中分开任务求解工具与评估权限，通过[智能体规划与反馈执行](../methods/agent-planning-feedback.md)记录发现失败、修改和保留三个环节。

## 局限与风险

真实部署保留独立授权与操作者判定；仿真中的工具覆盖与原生终局规则不能直接视作真机能力。

## 结论

平台让三类决策可以按各自的输入、权限与产物被检查；复用是否有稳定收益仍需要同预算、留出任务和重复运行的独立评测。

## 关联页面

- [操作任务](../tasks/manipulation.md) · [RoboDojo](./robodojo.md)

## 推荐继续阅读

- [官方平台文档](https://roboagentlab.github.io/docs/)

## 参考来源

- [来源归档 1](../../sources/papers/roboagentlab_arxiv_2611_39431.md)
- [来源归档 2](../../sources/sites/roboagentlab.md)
- [来源归档 3](../../sources/repos/roboagentlab.md)
