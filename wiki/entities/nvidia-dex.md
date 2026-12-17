---
type: entity
project_id: nvidia-dex
code: https://github.com/NVlabs/Dex
repository_owner: NVlabs
institutions: [nvidia]
tags: [repo, dexterous-manipulation, isaac-lab]
status: complete
updated: 2026-12-17
original: ../../sources/repos/nvidia-dex-v1.md
sources:
  - ../../sources/repos/nvidia-dex-v1.md
related:
  - ../methods/teacher-student-dagger-training.md
  - ../methods/sim2real-transfer-workflow.md
  - ../tasks/manipulation.md
summary: "把场景、传感器、奖励和动作组装为按需取值的任务图，训练和部署复用同一声明。"
---

# NVIDIA Dex：灵巧任务组合、训练与仿真部署 | NVIDIA Dex: Dexterous Task Composition, Training, and Sim Deployment

## 一句话定义

把场景、传感器、奖励和动作组装为按需取值的任务图，训练和部署复用同一声明。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
|---|---|---|
| RL | Reinforcement Learning | 强化学习 |
| PPO | Proximal Policy Optimization | 工具链支持的训练算法 |
| GPU | Graphics Processing Unit | 可用于批量仿真、控制或训练 |

## 为什么重要

将「任务是什么」「策略如何学习」和「机器人如何执行」分开，能在保留可核对接口的同时替换单个组件。

## 核心机制

利用仿真特权状态训练 PPO 教师，再用 DAgger 将行为蒸馏到立体视觉或视触觉学生。训练保存部署计划、各端口形状与类型、声明摘要和检查点；部署主机按记录重建节点并检查接口。

```mermaid
flowchart LR
    N0["任务 YAML"] --> N1["任务图"] --> N2["教师与学生训练"] --> N3["保存检查点和部署计划"] --> N4["仿真部署"]
```

## 工程实践

先固定发布分支、仿真后端、机器人配置与输入输出，再用小样例验收。下面是按[固定版本源码](https://github.com/NVlabs/Dex/blob/03df2eb0cca1c6830a54d78fb0ed7bfabafc74c1/src/dextrah/deployment/program/host.py)和[官方架构说明](https://github.com/NVlabs/Dex/blob/03df2eb0cca1c6830a54d78fb0ed7bfabafc74c1/docs/manual/tutorial-deploy.md)整理的时序，非实跑记录。

```mermaid
sequenceDiagram
    participant A as 部署启动器
    participant B as ProgramRobotHost
    participant C as 仿真 plant
    A->>B: 解析运行记录并核对部署计划
    B->>C: 取观测与执行控制目标
    C-->>A: 返回执行状态或更新结果
```

## 局限

ADEPT 的公开配方覆盖 Rizon–Sharpa FMB 插入的物体重定向预训练、BC/PPO 后训练与视觉或视触觉蒸馏。仓库内部署接仿真 plant，不含真机路径；洗碗架任务不在维护配方中，也未确立论文实验所用代码版本。

[发布许可证](https://github.com/NVlabs/Dex/blob/03df2eb0cca1c6830a54d78fb0ed7bfabafc74c1/LICENSE) §3.3 限 NVIDIA 处理器上的非商业研究或评估。

## 关联

- [训练或迁移方法](../methods/teacher-student-dagger-training.md)
- [相关工程方法](../methods/sim2real-transfer-workflow.md)
- [操作任务](../tasks/manipulation.md)
- [DexRL](./nvidia-dexrl.md) 负责学习；[DexScale](./paper-dexscale.md) 可编排分布式实验；[Fabrics](./nvidia-fabrics.md) 提供几何控制；[ADEPT](./paper-adept-dexterity.md) 是配方对应的研究工作。

## 参考来源

- [NVlabs 官方代码](https://github.com/NVlabs/Dex)
- [固定版本归档](../../sources/repos/nvidia-dex-v1.md)

## 继续阅读

- [官方手册](https://github.com/NVlabs/Dex/blob/03df2eb0cca1c6830a54d78fb0ed7bfabafc74c1/docs/manual/tutorial-deploy.md)
- [Dex 工具链分工](./nvidia-dexrl.md)
