---
type: entity
project_id: nvidia-fabrics
code: https://github.com/NVlabs/Fabrics
repository_owner: NVlabs
institutions: [nvidia]
tags: [repo, dexterous-manipulation, isaac-lab]
status: complete
updated: 2026-12-17
original: ../../sources/repos/nvidia-fabrics-v1.md
sources:
  - ../../sources/repos/nvidia-fabrics-v1.md
related:
  - ../methods/sim2real-transfer-workflow.md
  - ../methods/mit-joint-impedance-mode-tuning.md
  - ../tasks/manipulation.md
summary: "将关节或掌部目标与已配置的避障、限位约束转成关节加速度。"
---

# NVIDIA Fabrics：批量几何织物控制 | NVIDIA Fabrics: Batched Geometric Fabric Control

## 一句话定义

将关节或掌部目标与已配置的避障、限位约束转成关节加速度。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
|---|---|---|
| RL | Reinforcement Learning | 强化学习 |
| PPO | Proximal Policy Optimization | 工具链支持的训练算法 |
| GPU | Graphics Processing Unit | 可用于批量仿真、控制或训练 |

## 为什么重要

将「任务是什么」「策略如何学习」和「机器人如何执行」分开，能在保留可核对接口的同时替换单个组件。

## 核心机制

从关节位置与速度出发，任务映射定义掌部、关节限位和碰撞球空间；在各空间计算度量及力，再通过映射回拉到关节空间，并由积分器推进状态。Warp 与 PyTorch 支持整批计算。

```mermaid
flowchart LR
    N0["关节状态和目标"] --> N1["任务映射"] --> N2["吸引及排斥项"] --> N3["回拉"] --> N4["积分"]
```

## 工程实践

先固定发布分支、仿真后端、机器人配置与输入输出，再用小样例验收。下面是按[固定版本源码](https://github.com/NVlabs/Fabrics/blob/18999ed1b7da2a353ec62358aaa250efe1d0fd85/docs/manual/examples/first_fabric.py)和[官方架构说明](https://github.com/NVlabs/Fabrics/blob/18999ed1b7da2a353ec62358aaa250efe1d0fd85/docs/manual/concepts.md)整理的时序，非实跑记录。

```mermaid
sequenceDiagram
    participant A as first_fabric.py
    participant B as GlobalFabric
    participant C as DisplacementIntegrator
    A->>B: 以目标和关节反馈更新特征
    B->>C: 求解并推进位置和速度
    C-->>A: 返回执行状态或更新结果
```

## 局限

CPU 示例积分四套 Franka 的模型状态，不需要 Isaac Sim；仓库也有 Isaac Lab 示例。控制器稳定性、已建模碰撞和限位约束不等于整机安全认证；真机仍须验证几何、延迟、接触与硬件保护。

[发布许可证](https://github.com/NVlabs/Fabrics/blob/18999ed1b7da2a353ec62358aaa250efe1d0fd85/LICENSE) §3.3 限 NVIDIA 处理器上的非商业研究或评估。

## 关联

- [训练或迁移方法](../methods/sim2real-transfer-workflow.md)
- [相关工程方法](../methods/mit-joint-impedance-mode-tuning.md)
- [操作任务](../tasks/manipulation.md)

## 参考来源

- [NVlabs 官方代码](https://github.com/NVlabs/Fabrics)
- [固定版本归档](../../sources/repos/nvidia-fabrics-v1.md)

## 继续阅读

- [官方手册](https://github.com/NVlabs/Fabrics/blob/18999ed1b7da2a353ec62358aaa250efe1d0fd85/docs/manual/concepts.md)
- [Dex 工具链分工](./nvidia-dex.md)
