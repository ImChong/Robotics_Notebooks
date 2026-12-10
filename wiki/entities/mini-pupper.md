---
type: entity
tags: [quadruped, open-source, education, ros2, sim2real, raspberry-pi]
status: complete
updated: 2026-12-10
project_id: mini-pupper
code: https://github.com/mangdangroboticsclub/mini_pupper
original:
  - ../../sources/repos/mini_pupper.md
summary: "Mini Pupper：MangDang 的小型开源四足，自研 3-DoF coreless 智能舵机 + Raspberry Pi，支持 ROS/ROS2、OpenCV、OAK-D 与 MuJoCo/Isaac RL，Apache-2.0。"
related:
  - ./quadruped-robot.md
  - ./stanford-doggo-and-pupper.md
  - ../concepts/sim2real.md
  - ../concepts/ros2-basics.md
  - ../overview/robot-open-source-wechat-githubstore-18-projects.md
  - ../overview/quadruped-open-source-projects-technology-map.md
sources:
  - ../../sources/repos/mini_pupper.md
  - ../../sources/blogs/wechat_githubstore_18_open_source_robot_projects.md
  - ../../sources/blogs/wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md
---

# Mini Pupper

## 一句话定义

**Mini Pupper** 是 MangDang 推出的小型开源四足机器人，仓库 [mangdangroboticsclub/mini_pupper](https://github.com/mangdangroboticsclub/mini_pupper)。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BSP | Board Support Package | 板级支持包 |
| ROS | Robot Operating System | 机器人中间件 |
| RL | Reinforcement Learning | 强化学习 |
| DIY | Do It Yourself | 自己动手 |

## 为什么重要

- 价格门槛低于大型四足，又覆盖 ROS 与 RL 两条学习线。
- 在微信文章《想进入机器人领域吗？学习这18个开源项目就够了》中排第 **6** 位。

## 核心机制

Mini Pupper 围绕自研 3-DoF 无芯智能舵机 **MD-300-150** 与 Better Actuator Models（BAM）摩擦物理建模组织软硬件栈：`mangdangroboticsclub/mini_pupper` 主仓库托管项目总览、舵机规格与文档索引，具体可运行模块拆分为 `minipupper-4-mcu`（MCU 固件与 SPI 舵机 SDK）、`mini_pupper_ros`（ROS 2 Jazzy + micro-ROS 导航与 SLAM）、`mini_pupper_4_sim`（MuJoCo / Isaac RL 与 ONNX 导出）及 BSP 仓库。

## 工程实践

- 适合学习 ROS 2 与物理 AI：先按 `mini_pupper` README 索引定位对应子仓库（`mini_pupper_ros`、`mini_pupper_4_sim`、`minipupper-4-mcu`），再沿在线手册跑通仿真与实机部署。
- 实机调试前需结合 MD-300-150 规格书与 BAM 参数核对舵机零位和通信速率。

## 机制与架构图

```mermaid
flowchart LR
    HW["Mini Pupper 硬件 (自研 3-DoF coreless 舵机 + Raspberry Pi + OAK-D)"]
    SW["软件与中间件 (完整 BSP + ROS / ROS 2 + OpenCV)"] --> HW
    RL["RL 仿真训练 (MuJoCo / NVIDIA Isaac)"] -->|"Sim-to-Real 步态迁移"| HW
```

## 源码运行时序图

**不适用**：核查 `mangdangroboticsclub/mini_pupper`（`main` 分支）全库文件树后，本仓库仅托管项目文档、舵机规格与配图（`README.md`、`docs/actuator/MD-300-150/README.md`、`docs/software/README.md`、`docs/software/servo_sdk/README.md`、`docs/software/servo_studio/README.md`、`docs/images/`），仓库自身不包含可运行源码或构建入口。`README.md` 与 `docs/software/README.md` 指向的实际可运行代码分布于独立子仓库：`minipupper-4-mcu`（含 `main/robot/driver_board.c` 舵机 SPI SDK）、`mini_pupper_ros`（ROS 2 / micro-ROS）、`mini_pupper_4_sim`（MuJoCo / Isaac RL 与 ONNX 导出）及 `mini_pupper_bsp` / `mini_pupper_2_bsp`。

## 局限与风险

- 本页仅基于一篇第三方公众号文章，规格数字可能随版本变化。
- 仓库迁移、分叉和许可证以官方当前状态为准。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，理解策略训练的优化目标。
- [腿足运动控制](../tasks/locomotion.md) — 延伸阅读，理解腿足移动任务。
- [quadruped-robot](./quadruped-robot.md)
- [stanford-doggo-and-pupper](./stanford-doggo-and-pupper.md)
- [sim2real](../concepts/sim2real.md)
- [ros2-basics](../concepts/ros2-basics.md)
- [机器人开源项目 18 例（微信 GitHubStore）索引](../overview/robot-open-source-wechat-githubstore-18-projects.md)

## 推荐继续阅读

- [mini_pupper 仓库](https://github.com/mangdangroboticsclub/mini_pupper)

## 参考来源

- [mini_pupper.md](../../sources/repos/mini_pupper.md)
- [wechat_githubstore_18_open_source_robot_projects.md](../../sources/blogs/wechat_githubstore_18_open_source_robot_projects.md)
