---
type: entity
project_id: nvidia-dexrl
code: https://github.com/NVlabs/DexRL
repository_owner: NVlabs
institutions: [nvidia]
tags: [repo, dexterous-manipulation, isaac-lab]
status: complete
updated: 2026-12-17
original: ../../sources/repos/nvidia-dexrl-v1.md
sources:
  - ../../sources/repos/nvidia-dexrl-v1.md
related:
  - ../methods/reinforcement-learning.md
  - ../methods/ppo.md
  - ../tasks/manipulation.md
summary: "用命名张量和 YAML 拼装策略网络，并将算法、回放规则与训练运行方式分开。"
---

# NVIDIA DexRL：可组合的机器人强化学习库 | NVIDIA DexRL: Composable Robot Reinforcement Learning

## 一句话定义

用命名张量和 YAML 拼装策略网络，并将算法、回放规则与训练运行方式分开。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
|---|---|---|
| RL | Reinforcement Learning | 强化学习 |
| PPO | Proximal Policy Optimization | 工具链支持的训练算法 |
| GPU | Graphics Processing Unit | 可用于批量仿真、控制或训练 |

## 为什么重要

将「任务是什么」「策略如何学习」和「机器人如何执行」分开，能在保留可核对接口的同时替换单个组件。

## 核心机制

PPO、SAC、TD3、DAgger 与 SAPG 对应不同任务配方和存储要求。单进程先解析环境形状、绑定算法张量声明，再由 LocalCollector 写 SlotBuffer，学习器读数据更新策略并保存元数据和检查点。

```mermaid
flowchart LR
    N0["环境定义"] --> N1["策略图与算法"] --> N2["采样"] --> N3["本地缓冲"] --> N4["更新及检查点"]
```

## 工程实践

先固定发布分支、仿真后端、机器人配置与输入输出，再用小样例验收。下面是按[固定版本源码](https://github.com/NVlabs/DexRL/blob/ea404ae5d95c3c283f44be3d04e629811fd97989/scripts/train.py)和[官方架构说明](https://github.com/NVlabs/DexRL/blob/ea404ae5d95c3c283f44be3d04e629811fd97989/docs/manual/architecture.md)整理的时序，非实跑记录。

```mermaid
sequenceDiagram
    participant A as scripts/train.py
    participant B as LocalCollector
    participant C as Algorithm
    A->>B: 装备环境及本地缓冲
    B->>C: 读取声明的数据并更新
    C-->>A: 返回执行状态或更新结果
```

## 局限

可在 Isaac Lab 本地独立运行；torchrun 模式每个 rank 持有本地环境与缓存，不等于 DexScale 的独立采集进程。官方 Ant 短训是 smoke，不是灵巧手任务效果验证。

[发布许可证](https://github.com/NVlabs/DexRL/blob/ea404ae5d95c3c283f44be3d04e629811fd97989/LICENSE) §3.3 限 NVIDIA 处理器上的非商业研究或评估。

## 关联

- [训练或迁移方法](../methods/reinforcement-learning.md)
- [相关工程方法](../methods/ppo.md)
- [操作任务](../tasks/manipulation.md)

## 参考来源

- [NVlabs 官方代码](https://github.com/NVlabs/DexRL)
- [固定版本归档](../../sources/repos/nvidia-dexrl-v1.md)

## 继续阅读

- [官方手册](https://github.com/NVlabs/DexRL/blob/ea404ae5d95c3c283f44be3d04e629811fd97989/docs/manual/architecture.md)
- [Dex 工具链分工](./nvidia-dex.md)
