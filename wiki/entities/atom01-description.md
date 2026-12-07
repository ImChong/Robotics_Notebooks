---
type: entity
tags: [humanoid, urdf, model, kinematics, roboparty]
status: complete
updated: 2026-12-07
related:
  - ./roboto-origin.md
  - ./atom01-hardware.md
  - ./roboparty-train.md
sources:
  - ../../sources/repos/atom01_description.md
summary: "Atom01_description 提供 Atom01 的 URDF 与网格模型资源，是仿真、控制与可视化共享的统一模型基线。"
original:
  - ../../sources/repos/atom01_description.md
---

# Atom01 Description
> **范围说明（复核于2026-10-23）**：本页是基于 2026-04-25 归档快照整理的职责概述；上游仓库和接口可能变化，具体依赖、支持硬件与构建步骤请以各仓库当前 README、release 和代码为准。


## 一句话定义

**atom01_description** 是 Atom01 的机器人描述仓库，主要提供 URDF、网格和模型配置，用于连接硬件实体与仿真/控制软件。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| URDF | Unified Robot Description Format | 统一机器人描述格式 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 训练、仿真、部署共用同一模型描述可降低系统不一致。
- 为动力学建模、碰撞模型和可视化提供统一基准。
- 是 Sim2Sim/Sim2Real 问题定位的重要锚点。

## 核心原理

- **URDF 模型**：关节拓扑、链接参数、惯性与约束。
- **网格资源**：可视化与碰撞几何。
- **模型配置**：供训练与部署管线读取。

## 机制与架构图

```mermaid
flowchart LR
  HW["atom01_hardware（CAD / PCB / BOM 物理资产）"] --> Desc["atom01_description（统一机器人模型基线）"]
  Desc --> URDF["URDF 模型（关节拓扑、链接参数、惯性与约束）"]
  Desc --> Mesh["网格资源（可视化与碰撞几何）"]
  Desc --> Cfg["模型配置"]
  URDF --> Downstream["下游共享：仿真训练（atom01_train）/ 重定向与动力学验证 / 真机部署（atom01_deploy）"]
  Mesh --> Downstream
  Cfg --> Downstream
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 维护者
  participant C as check_limits.py
  participant U2 as URDF
  participant M as MJCF
  U->>C: 启动模型限位校验
  C->>U2: 提取基准关节限位
  C->>M: 逐关节对照 range 与容差
  C->>U: 打印差异并返回状态
```

图选用 Atom01 Description 公开的模型一致性校验。主体交付仍为机器人描述资源。

> 核对依据（2026-12-07）：[`Roboparty/atom01_description@9634c8b3`](https://github.com/Roboparty/atom01_description/tree/9634c8b357255fac0e9f9ba5f0486ccb04cc7019) 的 [`scripts/check_limits.py`](https://github.com/Roboparty/atom01_description/blob/9634c8b357255fac0e9f9ba5f0486ccb04cc7019/scripts/check_limits.py)。

## 常见误区或局限

- 误区：URDF 正确就等于真机可控。实际上还受摩擦、延迟、驱动器参数误差影响。
- 局限：仅描述静态模型结构，无法单独覆盖固件时序与执行器非线性。

## 工程实践

修改关节限位时同时核验 URDF 与实际使用的 MJCF 变体，再核对单位、符号和关节名称。

## 参考来源

- [sources/repos/atom01_description.md](../../sources/repos/atom01_description.md)
- [Roboparty/atom01_description](https://github.com/Roboparty/atom01_description)

## 关联页面

- [GMR: 通用动作重定向](../methods/motion-retargeting-gmr.md) — 人体参考映射到机器人前需核对骨架、轴向和关节限位，模型资源本身不是重定向算法。
- [Inverse Dynamics Control（逆动力学控制，IDC）](../methods/inverse-dynamics-control.md) — URDF 惯量、单位和关节定义会影响力矩计算，仅可视化加载成功不足以证明动力学正确。

- [Roboto Origin（开源人形机器人基线）](./roboto-origin.md)
- [Atom01 Hardware](./atom01-hardware.md)
- [Atom01 Train](./roboparty-train.md)

## 推荐继续阅读

- [sources/notes/urdf.md](../../sources/notes/urdf.md)
- [Atom01 Deploy](./roboparty-deploy.md)
