---
type: entity
tags: [humanoid, hardware, cad, pcb, bom, roboparty]
status: complete
updated: 2026-12-07
related:
  - ./roboto-origin.md
  - ./open-source-humanoid-hardware.md
  - ./humanoid-robot.md
  - ../concepts/text-to-cad.md
sources:
  - ../../sources/repos/atom01_hardware.md
summary: "Atom01_hardware 是 Roboparty Atom01 的机械与电子设计仓库，包含 CAD/PCB/BOM 等复现机器人本体的关键资料。"
original:
  - ../../sources/repos/atom01_hardware.md
---

# Atom01 Hardware
> **范围说明（复核于2026-10-23）**：本页是基于 2026-04-25 归档快照整理的职责概述；上游仓库和接口可能变化，具体依赖、支持硬件与构建步骤请以各仓库当前 README、release 和代码为准。


## 一句话定义

**Atom01_hardware** 是 Roboparty Atom01 机器人的硬件主仓库，负责承载机械结构、电子设计与物料清单等硬件资产。当前仓库以 `rpo_hardware` 名称维护，Atom01 对应其中的 V1.0 历史设计目录。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CAD | Computer-Aided Design | 计算机辅助设计，硬件结构建模 |
| PCB | Printed Circuit Board | 印刷电路板 |
| BOM | Bill of Materials | 物料清单，硬件零部件列表 |
| URDF | Unified Robot Description Format | 统一机器人描述格式 |

## 为什么重要

- 它定义了 Atom01 实体平台的“物理边界条件”（尺寸、质量、关节布局、执行器装配）。
- 是 `atom01_description`（URDF）与 `atom01_firmware`（底层执行）的上游基础。
- 对 DIY 人形平台的成本评估、维护难度评估、可替代器件选型有直接意义。

## 核心原理

- **结构设计层**：CAD 与装配结构文件。
- **电子设计层**：PCB 与接口布局。
- **供应链层**：BOM 与采购映射。

## 机制与架构图

```mermaid
flowchart TD
  HW["Atom01_hardware（实体可复现主仓库）"] --> Mech["结构设计层（CAD 与装配结构）"]
  HW --> Elec["电子设计层（PCB 与接口布局）"]
  HW --> Supply["供应链层（BOM 与采购映射）"]
  Mech --> Desc["下游模型：atom01_description（URDF）"]
  Elec --> FW["下游执行：atom01_firmware（底层固件）"]
  Mech --> Body["实体装配与关节标定"]
  Supply --> Body
  Body --> Loop["与 atom01_deploy 及训练模型形成部署闭环"]
```

## 源码运行时序图

**不适用**。Atom01 对应的上游主仓发布机械件、PCB 和组装资料。训练与部署有独立仓库，硬件资产目录没有运行时入口。

> 核对依据（2026-12-07）：[`Roboparty/Atom01_hardware@e60f6745`](https://github.com/Roboparty/Atom01_hardware/tree/e60f6745b27b2331dff28c01284c1fe6cee74d42) 的 [`README.md`](https://github.com/Roboparty/Atom01_hardware/blob/e60f6745b27b2331dff28c01284c1fe6cee74d42/README.md)。

## 常见误区或局限

- 误区：有了硬件仓库就能直接跑策略。实际上还需要 `atom01_deploy`、`atom01_firmware` 与训练模型闭环。
- 局限：开源硬件文档通常偏原型阶段，工业级可靠性验证仍需大量自测。

## 工程实践

按硬件版本成套保存机械模型、执行器型号和 PCB。下游训练与控制应使用同版本关节定义。

## 参考来源

- [sources/repos/atom01_hardware.md](../../sources/repos/atom01_hardware.md)
- [Roboparty/Atom01_hardware](https://github.com/Roboparty/Atom01_hardware)

## 关联页面

- [Humanoid Locomotion (人形机器人移动)](../tasks/humanoid-locomotion.md) — CAD/PCB/BOM 是搭建本体的输入，行走能力还取决于装配、控制和标定。
- [PID Control（比例-积分-微分控制）](../methods/pid-control.md) — 装配后的关节反馈验证可沿位置/速度控制读法组织，硬件仓不替代具体控制实现。

- [Roboto Origin（开源人形机器人基线）](./roboto-origin.md)
- [开源人形机器人硬件方案对比](./open-source-humanoid-hardware.md)
- [Humanoid Robot](./humanoid-robot.md)
- [文字生成 CAD（Text-to-CAD）](../concepts/text-to-cad.md)

## 推荐继续阅读

- [Atom01 Description](./atom01-description.md)
- [Atom01 Firmware](./atom01-firmware.md)
