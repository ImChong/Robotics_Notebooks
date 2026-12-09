---
type: entity
project_id: g1-ssr
code: https://github.com/harryma03/g1-ssr
status: complete
updated: 2026-12-09
tags: [humanoid, unitree-g1, locomotion, mujoco]
summary: "双向台阶 SSR 结合前视深度、本体历史和循环地形记忆训练 G1 前进、暂停与退回。"
original:
  - ../../sources/repos/g1-ssr.md
sources:
  - ../../sources/repos/g1-ssr.md
related:
  - ../tasks/stair-obstacle-perceptive-locomotion.md
  - ../tasks/humanoid-locomotion.md
  - ../methods/ppo.md
---

# G1-SSR：前视相机与地形记忆的双向台阶运控 | G1-SSR: Front-View Perception and Terrain Memory for Bidirectional Stairs

## 一句话定义

双向台阶 SSR 结合前视深度、本体历史和循环地形记忆训练 G1 前进、暂停与退回。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PPO | Proximal Policy Optimization | 阶梯策略优化 |
| TBPTT | Truncated Backpropagation Through Time | 地图分支长序列反传 |
| ONNX | Open Neural Network Exchange | 旧合同 Sim2Sim 使用的模型格式 |

## 为什么重要

比较 [台阶与障碍感知运控](../tasks/stair-obstacle-perceptive-locomotion.md)与[人形机器人行走](../tasks/humanoid-locomotion.md)时，要把训练任务、模型输入及评测协议对齐，否则同一个机器人平台也不能直接对比成功率。

## 核心原理

默认新训统一 22×11 地图：actor 179 维（96 本体、48 SSR、3 速度、32 地形记忆）、critic 与落脚模型特权输入 461 维、动作 29 维。前视视野之外的地形由时序记忆承接，地图真值不直接送入 actor。每轮策略示例采样 32 步，地图更新 16 步热身加 128 步反传，默认第 5 轮开始、以后每 4 轮。续训沿用检查点合同；旧版后退残差训练保留 399 维 critic 布局，不能混用。

## 流程总览

```mermaid
flowchart LR
    A["前视深度与本体历史"] --> B["循环感知和地形记忆"]
    B --> C["29 维策略动作"]
    C --> D["mjlab 往返课程与特权监督"]
    D --> A
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant E as train_bidirectional_ssr.py
    participant R as BidirectionalSSRRunner
    participant S as mjlab 环境
    participant W as PPO 与地图更新
    E->>R: 选择统一地图或旧合同并调用 launch_training
    loop 训练迭代
        R->>S: 根据课程收集前进、暂停和后退转移
        S-->>R: 返回深度、本体数据和地图监督
        R->>W: 从短窗口更新 PPO
        W-->>R: 长窗口就绪后按热身与反传边界更新地形分支
    end
```

## 工程实践与验证边界

旧版 Sim2Sim 脚本读取导出配置，从深度射线和本体历史构造推理输入，与循环 hidden 一起送入 ONNX Runtime；动作缩放后由 PD 带动 MuJoCo 步进。维护者记录的 RTX 4090 Stage 0 三轮容量诊断、10 项 CPU 测试及未训练 ONNX 六步验证，不是完成训练的往返成功率。未核实新版完整评测或真机；README 的 97% 跟踪与约 90% 未跌倒属于上游并列 SuperMimic 任务。

## 局限与风险

CC BY-NC 4.0，第三方代码和资源遵循各自条款。来自 InstinctMJ SSR 的扩展，并列的 SuperMimic 代码和素材不能代指当前双向台阶方案。 源码审阅不等于运行训练、仿真或实机；在复现或接入前须核对动作和关节接口。

## 参考来源

- [固定版源码归档](../../sources/repos/g1-ssr.md)

## 关联页面

- [台阶与障碍感知运控](../tasks/stair-obstacle-perceptive-locomotion.md)
- [人形机器人行走](../tasks/humanoid-locomotion.md)
- [PPO](../methods/ppo.md)

## 推荐继续阅读

- [开发者文档与代码树](https://github.com/harryma03/g1-ssr/tree/1c3e690b982e3b0985e0009fcd7dff3e3c6b49fd)
