---
type: entity
project_id: habit-human-aware-manipulation
tags: [paper, dataset, human-robot-interaction, bimanual-manipulation]
status: complete
updated: 2026-12-10
arxiv: "2606.31682"
venue: "NeurIPS 2026 Evaluations and Datasets Track"
project: "https://habit-dataset.github.io/"
code: "https://github.com/HABIT-dataset/HABIT-policy-training"
summary: "HABIT 在有人共处的空间采集 60 项双臂操作任务，区分共同合作、并行共事和人工指引，用于评估人感知策略。"
original: ../../sources/papers/habit-arxiv-2606-31682.md
sources:
  - ../../sources/papers/habit-arxiv-2606-31682.md
  - ../../sources/repos/habit-policy-training.md
related:
  - ../tasks/bimanual-manipulation.md
  - ../tasks/manipulation.md
institutions:
  - kaist
---

# HABIT：双臂操作中的人机交互示范数据集｜Human-Aware Behavior and Interaction Training Dataset for Robot Manipulation

## 一句话定义

用同场人机示范训练机器人在合作、并行作业和手势指引中做出与人协调的动作，而不只完成孤立的物体操作。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| HABIT | Human-Aware Behavior and Interaction Training | 有人共处的操作示范数据集 |
| HRI | Human-Robot Interaction | 人机交互 |
| VLA | Vision-Language-Action | 用两种策略做微调对照 |

## 为什么重要

只学无人示范，策略没有机会看到别人的手伸进工作区时应怎样让行，也学不到何时等待协作者或怎样响应指向手势。

| 维度 | 数据范围 |
| --- | --- |
| 规模 | 10,563 回合、164.19 小时、60 项任务 |
| 模态 | 双 Franka FR3，两臂末端状态和动作、5 路 RGB（论文训练用机器人侧 3 路）、双方子任务边界 |
| 许可证 | 数据 CC BY 4.0；训练代码遵循仓库与上游条款 |
| 重定向就绪度 | LeRobot v2 可用于双 FR3 微调，但没有其它本体的即插即用重定向或上机安全认证 |

## 核心机制

- **Collaborator：** 双方完成一个共同目标，工作流显式表达先后依赖。
- **Coworker：** 各做各的，但共享工作区；需要反应式让行和避免接触。
- **Supervisor：** 人用语言或指向指导目标，策略需将指令与现场动作结合。

遥操作员在收集时对现场动作作出反应，同时记录边界。评测不仅检查物体结果，还按任务协议检查工作流依赖与接触违规。

## 流程总览

```mermaid
flowchart LR
  A[三种交互角色] --> B[编排人与机器人子任务]
  B --> C[同场响应式遥操作]
  C --> D[对齐视频、动作与边界]
  D --> E[微调双臂策略]
  E --> F[检查结果、依赖与接触]
```

## 工程实践：源码运行时序图

两条训练路径均使用机器人侧三路图像，公开小样不是论文主实验的预算。

```mermaid
sequenceDiagram
  participant U as 训练入口
  participant D as HABIT LeRobot v2
  participant P as OpenPI local_training
  participant G as GR00T launch_finetune
  alt π0.5
    U->>P: 解析 .env.habit
    P->>D: 按配置准备小样或本地数据
    P->>P: 映射字段并建立归一化统计
    P->>P: 执行 OpenPI train.main
  else GR00T N1.6
    U->>G: 指定本地数据与 habit_config
    G->>D: 读取状态、动作与相机字段
    G->>G: 微调并保存检查点
  end
```

### 源码运行时序图

官方仓库 `HABIT-dataset/HABIT-policy-training` 提供模型推理/评测/部署入口 `PI05/openpi/packages/openpi-client/src/openpi_client/runtime/agents/policy_agent.py`、`Gr00t-N1.6/gr00t/policy/server_client.py` 与 `PI05/openpi/packages/openpi-client/src/openpi_client/runtime/agent.py`（代码检出 `PolicyAgent, MsgSerializer, EndpointHandler`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as PI05/openpi/packages/openpi-client/src/openpi_cl
    participant SRV as Gr00t-N1.6/gr00t/policy/server_client.py
    participant MOD as PI05/openpi/packages/openpi-client/src/openpi_cl
    participant ROB as typing_extensions
    CLI->>SRV: Start policy runner via main
    ROB->>SRV: Send multi-view image, state, and task instruction
    SRV->>MOD: Forward world/action model PolicyAgent
    MOD-->>ROB: Return denoised / decoded action chunk for closed-loop step
```

## 实验与评测

六项任务、每条件每个任务 20 次真机试验。π0.5 在 Waste Sorting 从 10% 到 40%，Box Packaging 从 50% 到 65%，Donut Serving 两种数据均为 95%。协作组必须有人才能执行，两项没有 Robot-only 对照。对同一模型，论文固定训练 5,000 步和批大小 128；不能据此把两种模型绝对成绩当作架构公平排名。

## 与其他工作对比

与无人示范的主要区别是同场人的等待、动作或手势成为数据的一部分。样本效率实验中，中期训练排除六个评估任务，再在目标任务各自微调；Shelf Cleaning 用 100 条示范取得 60%，直接微调用 200 条仍未超过 45%，不是零样本结果。

## 结论

要验证人感知能力，先选一个确实需要协调的任务，在相同场景下分别记录任务成败、违规接触与工作流时序。

## 局限与风险

主要采集条件是单一环境、10 名参与者、一人一机；结果不能替代安全控制、急停及新场地评估。数据包含可识别人士的画面，遵守来源许可、隐私和授权范围。未运行训练、仿真或真机；未将开源训练脚本等同于已经发布的任务检查点。

## 关联页面

- [双臂操作](../tasks/bimanual-manipulation.md)
- [机器人操作](../tasks/manipulation.md)

## 参考来源

- [论文与官网核对](../../sources/papers/habit-arxiv-2606-31682.md)
- [数据集与训练仓库归档](../../sources/repos/habit-policy-training.md)

## 推荐继续阅读

- 查看论文 [v2 的附录 C–G](https://arxiv.org/html/2606.31682v2)，按案例复现依赖条件与评测规则。
