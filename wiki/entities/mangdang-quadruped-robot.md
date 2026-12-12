---
type: entity
project_id: mangdang-quadruped-robot
tags:
  - repo
  - independent
  - quadruped
  - ros2
  - mini-pupper
  - sim2real
status: complete
updated: 2026-12-12
code: https://github.com/mangdangroboticsclub/QuadrupedRobot
related:
  - ../entities/quadruped-robot.md
  - ../entities/mini-pupper.md
  - ../concepts/sim2real.md
  - ../overview/quadruped-open-source-projects-technology-map.md
sources:
  - ../../sources/repos/last500-20261212-0067-mangdang-quadruped-robot.md
  - ../../sources/repos/mangdang_quadruped_robot.md
  - ../../sources/blogs/wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md
summary: "mangdangroboticsclub/QuadrupedRobot 是 MangDang 的 Mini Pupper 系列软件仓库，README 当前主打 Mini Pupper 4：3-DoF coreless 智能舵机、ROS 2 Jazzy + micro-ROS、SLAM 与 Nav2。"
original: ../../sources/repos/last500-20261212-0067-mangdang-quadruped-robot.md
---

# MangDang QuadrupedRobot

**MangDang QuadrupedRobot**（[GitHub](https://github.com/mangdangroboticsclub/QuadrupedRobot)）来自 [古月居转载的四足机器人开源项目综述](https://mp.weixin.qq.com/s/pRGoPm41qYCNyHPWR6Dl6A)，属「ROS 生态」组。

## 一句话定义

**mangdangroboticsclub/QuadrupedRobot 是 MangDang 的 Mini Pupper 系列软件仓库，README 当前主打 Mini Pupper 4：3-DoF coreless 智能舵机、ROS 2 Jazzy + micro-ROS、SLAM 与 Nav2。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BAM | Better Actuator Models | 更好的执行器模型 |
| ROS 2 | Robot Operating System 2 | 第二代机器人中间件 |

## 为什么重要

- 综述把它放在「ROS 生态」这条技术路线下，作为可读源码的参照项目；横向对比见 [四足机器人开源项目技术地图：从极简运动学到研究级硬件（36 个 GitHub 项目）](../overview/quadruped-open-source-projects-technology-map.md)。
- 文中星标：1088（文章表述，入库日未复核）。

## 核心信息

| 项 | 内容 |
|----|------|
| **仓库** | [mangdangroboticsclub/QuadrupedRobot](https://github.com/mangdangroboticsclub/QuadrupedRobot) |
| **最近提交** | 2026-10-29 |
| **可达性** | `git ls-remote` 可达（2026-11-01） |
| **文章归类** | ROS 生态 |

## 文章说法核对

- **文章：** 文章只在附录清单列出（1088 星），未展开描述。
- **README / 核查：** README 称支持在仿真中训练神经网络策略并部署到实机（Sim2Real）、与 BAM（Better Actuator Models）兼容以刻画关节摩擦，并提供 ROS 2 Jazzy 与 micro-ROS 模板。
- **差异与保留：** 与库内 `mini-pupper`（mini_pupper 仓库）是同一厂商的不同仓库，故分开建节点。

## 机制与架构图

```mermaid
flowchart LR
    Sim["仿真环境训练 (神经网络策略 + BAM 关节摩擦建模)"] -->|"Sim2Real 部署"| HW["Mini Pupper 4 硬件 (3-DoF coreless 智能舵机)"]
    ROS["ROS 2 Jazzy + micro-ROS 模板"] --> Nav["上层感知与导航 (SLAM / Nav2)"]
    Nav --> HW
```

## 源码运行时序图

**不适用**：经 GitHub API 核查，`mangdangroboticsclub/QuadrupedRobot` 当前已重定向至 `mangdangroboticsclub/mini_pupper`（`main` 分支）。该仓库 `main` 分支仅存放说明文档、执行器手册与图像资源（`README.md`、`docs/actuator/MD-300-150/README.md`、`docs/software/README.md`、`docs/software/servo_sdk/README.md`、`docs/software/servo_studio/README.md`、`docs/images/`），不包含可编译或可执行的控制/仿真源码。`README.md` 与 `docs/software/servo_sdk/README.md` 注明可运行代码位于外部配套仓库：`minipupper-4-mcu`（`main/robot/driver_board.c` 等固件与 Servo SDK）、`mini_pupper_ros`（ROS 2 Jazzy / micro-ROS）、`mini_pupper_4_sim`（MuJoCo / Isaac RL 训练与 ONNX 导出）和 `bam`。

## 核心机制

旧 QuadrupedRobot URL 目前指向同组织的 Mini Pupper 总入口；Mini Pupper 4 的仿真/硬件接口不能反向证明原各代兼容。

## 工程实践：复核边界

按机型、ROS 发行版和驱动器核对可用性；本次未启动仿真。

## 局限与风险

按机型、ROS 发行版和驱动器核对可用性；本次未启动仿真。

## 关联页面

- [腿足运动控制](../tasks/locomotion.md) — 定位 Mini Pupper 的足式移动底座。
- [楼梯与障碍感知运动](../tasks/stair-obstacle-perceptive-locomotion.md) — 区分 Nav2 平面路径规划与足端跨障所需的地形感知。
- [quadruped-robot](../entities/quadruped-robot.md)
- [mini-pupper](../entities/mini-pupper.md)
- [sim2real](../concepts/sim2real.md)
- [quadruped-open-source-projects-technology-map](../overview/quadruped-open-source-projects-technology-map.md)

## 参考来源

- [一手原文核对](../../sources/repos/last500-20261212-0067-mangdang-quadruped-robot.md)：旧 QuadrupedRobot URL 目前指向同组织的 Mini Pupper 总入口；Mini Pupper 4 的仿真/硬件接口不能反向证明原各代兼容。

- [mangdang_quadruped_robot.md](../../sources/repos/mangdang_quadruped_robot.md)
- [wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md](../../sources/blogs/wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md)
- [原文（微信公众号）](https://mp.weixin.qq.com/s/pRGoPm41qYCNyHPWR6Dl6A)

## 推荐继续阅读

- [来源原文](https://github.com/mangdangroboticsclub/minipupper/blob/a9b77fc0707d9be6a2f9606f76de26472d9dff5c/README.md)
