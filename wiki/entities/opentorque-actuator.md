---
type: entity
tags: [hardware, actuator, qdd, open-source, odrive, planetary-gear]
status: complete
updated: 2026-12-07
related:
  - ../comparisons/open-source-qdd-actuator-projects.md
  - ./stanford-doggo-and-pupper.md
  - ./odri-solo-and-bolt.md
  - ./vesc.md
  - ./moteus.md
  - ./simplefoc.md
  - ./ironless-qdd-actuator.md
  - ../../roadmap/depth-torque-motor-design.md
  - ../queries/actuator-drive-chain-selection-loop.md
sources:
  - ../../sources/repos/opentorque_actuator.md
  - ../../sources/repos/vesc_bldc.md
  - ../../sources/personal/open_source_qdd_actuator_learning_curator.md
summary: "OpenTorque Actuator：经典开源准直驱关节（大尺寸外转子航模电机 + 8:1 行星减速 + 外置 ODrive + 编码器 + 3D 打印结构），适合快速做 QDD 样机；STEP/STL/BOM 公开，作者标注的 80 Nm 是理论峰值，不是连续额定值。"
original:
  - ../../sources/repos/opentorque_actuator.md
---

# OpenTorque Actuator（开源准直驱关节）

## 一句话定义

**OpenTorque Actuator**（[G-Levine/OpenTorque-Actuator](https://github.com/G-Levine/OpenTorque-Actuator)，[Hackaday](https://hackaday.io/project/159404-opentorque-actuator)）是经典 DIY **QDD** 关节：大尺寸外转子航模电机 + 8:1 行星减速 + 外置 **ODrive** + 编码器 + 3D 打印结构，定位为腿足用强力、可柔顺执行器。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| QDD | Quasi-Direct Drive | 准直驱，低减速比、高背驱动性的作动方案 |
| ODrive | ODrive motor controller | 作者原型采用的外置电机控制器 |
| FOC | Field-Oriented Control | 无刷电机的磁场定向控制 |
| BLDC | Brushless DC Motor | 无刷直流电机 |
| BOM | Bill of Materials | 物料清单，硬件零部件列表 |
| STL | Stereolithography file | 常见三角网格 3D 打印交换格式 |

## 为什么重要

- 设计叙事接近早期 Cassie / MIT Cheetah 类：**高扭矩密度电机 + 低减速 + 电流力矩控制**。
- 学习阶梯里适合作为 **第一个能转起来的低减速比关节**（在 SimpleFOC/moteus 之后、ODRI 之前）。
- 仓库直接给出 **STEP / STL / BOM / 爆炸图**，改机与复刻成本低。

## 开源资产（仓库布局）

| 路径/文件 | 内容 |
|-----------|------|
| `STEP/` | 装配/零件 STEP |
| `STL/` | 可打印件 |
| `Bill of Materials.csv` | BOM |
| `Print Instructions.txt` | 打印说明 |
| `images/` | 含 exploded view |
| Hackaday 项目页 | 装配叙事与迭代讨论 |

**开源状态：** **已公开**机械设计（CC BY-SA 4.0）。作者 v2 日志记录了 ODrive 方案；驱动固件不随本仓发布。

## 核心原理

```mermaid
flowchart LR
  mot["大尺寸外转子\n航模 BLDC"]
  belt["行星齿轮\n8:1"]
  out["关节输出"]
  vesc["外置 ODrive"]
  enc["编码器"]
  mot --> belt --> out
  vesc --> mot
  enc --> vesc
```

| 模块 | 角色 |
|------|------|
| 电机 | 大外转子航模电机提供高 \(K_t\) / 扭矩密度 |
| 传动 | 低减速比行星机构：放大力矩同时追求可背驱 |
| 驱动 | 外置 ODrive，非本仓交付 |
| 结构 | 3D 打印外壳与支架，快速迭代 |

## 源码运行时序图

**不适用**。OpenTorque-Actuator 发布机械执行器设计与说明。控制相关链接指向独立硬件和固件项目，该仓未提供与本设计对应的可运行入口。

> 核对依据（2026-12-07）：[`G-Levine/OpenTorque-Actuator@412762e9`](https://github.com/G-Levine/OpenTorque-Actuator/tree/412762e9a4ca424564d3ebed882db95ef4b22ed9) 的 [`README.md`](https://github.com/G-Levine/OpenTorque-Actuator/blob/412762e9a4ca424564d3ebed882db95ef4b22ed9/README.md)。

## 工程实践

| 步骤 | 做什么 |
|------|--------|
| 1 | 按 BOM 采购电机、传动件、轴承、编码器并单独选驱动 |
| 2 | 按 Print Instructions 打件并装配；对照爆炸图对位 |
| 3 | 台架核对电机与编码器配对、反馈方向及限流配置 |
| 4 | 台架测峰值/连续力矩与温升；再上腿/摆臂 |
| 5 | 进阶对照 [ODRI](./odri-solo-and-bolt.md) 双编码器与专用驱动 PCB |

## 局限与风险

- 体积、重量、轴承布置与抗冲击通常达不到成熟人形要求。
- 齿隙、尼龙齿轮磨损及热管理需自行验证。
- 未见可支持多轴 1 kHz 的原型验证。

## 关联页面

- [Joint Actuator Parameter Identification（关节执行器参数辨识）](../methods/joint-actuator-parameter-identification.md) — 电机辨识、编码器对齐与输出端摩擦/惯量表征需分开实施。
- [PID Control（比例-积分-微分控制）](../methods/pid-control.md) — 行星减速器与编码器组成的反馈环仍需台架响应验证，样机装配完成不等于控制整定完成。

- [开源 QDD 执行器项目对比](../comparisons/open-source-qdd-actuator-projects.md)
- [VESC](./vesc.md)
- [执行器驱动链选型闭环](../queries/actuator-drive-chain-selection-loop.md)
- [Stanford Doggo](./stanford-doggo-and-pupper.md)（同属准直驱思路，但采用同步带）
- [ODRI](./odri-solo-and-bolt.md)
- [moteus](./moteus.md)

## 参考来源

- [sources/repos/opentorque_actuator.md](../../sources/repos/opentorque_actuator.md)
- [sources/repos/vesc_bldc.md](../../sources/repos/vesc_bldc.md)
- [开源 QDD 执行器学习策展](../../sources/personal/open_source_qdd_actuator_learning_curator.md)

## 推荐继续阅读

- <https://github.com/G-Levine/OpenTorque-Actuator>
- <https://hackaday.io/project/159404-opentorque-actuator>
