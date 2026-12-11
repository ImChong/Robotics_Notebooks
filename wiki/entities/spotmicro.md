---
type: entity
tags: [quadruped, open-source, community, 3d-printing, raspberry-pi]
status: complete
updated: 2026-12-10
project_id: spotmicro
code: https://gitlab.com/custom_robots/spotmicroai
original:
  - ../../sources/sites/spotmicroai_docs.md
summary: "SpotMicro：社区开源四足，外观参考 Boston Dynamics Spot Mini，12 舵机 + 3D 打印 + Raspberry Pi；主仓库已迁至 GitLab，GitHub 有旧仓库与大量个人实现。"
related:
  - ./quadruped-robot.md
  - ./open-quadruped.md
  - ./mini-pupper.md
  - ../overview/robot-open-source-wechat-githubstore-18-projects.md
sources:
  - ../../sources/sites/spotmicroai_docs.md
  - ../../sources/blogs/wechat_githubstore_18_open_source_robot_projects.md
---

# SpotMicro

## 一句话定义

**SpotMicro** 是社区开源四足项目，设计基于 Boston Dynamics Spot Mini 的外观，原始 STL 由 KDY0523 在 Thingiverse 发布；主仓库 [GitLab custom_robots/spotmicroai](https://gitlab.com/custom_robots/spotmicroai)。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| STL | Stereolithography file | 3D 打印模型格式 |
| ROS | Robot Operating System | 机器人中间件 |
| RL | Reinforcement Learning | 强化学习 |
| ESP32 | Espressif ESP32 | 低成本 MCU |

## 为什么重要

- 社区驱动的低成本四足入门项目，同时是「分叉多、需甄别」的典型案例。
- 在微信文章《想进入机器人领域吗？学习这18个开源项目就够了》中排第 **9** 位。

## 核心机制

依据 [SpotMicroAI 官方文档](https://spotmicroai.readthedocs.io/en/latest/)，项目围绕 KDY0523 的 3D 打印结构构建低成本四足硬件与分层控制栈：执行层使用 Jetson Nano / Raspberry Pi 4 经 I2C PCA9685 驱动 12 路 MG996R 舵机，并接入 MPU-6050 IMU、超声波与摄像头；运动学层采用轻量化几何解析 3-DoF 腿部逆解输出 12 关节角；仿真与学习层在 PyBullet / OpenAI Gym 中结合 12 点 Bezier 步态（`env_tester.py`）与地形/动力学随机化的 ARS 强化学习（`spot_ars_eval.py`）进行策略训练与偏航纠偏，并配有早期 ROS 可视化入口（`spotmicroai showmodel.launch`）。

```mermaid
flowchart TD
    Design["KDY0523 原始 STL (3D 打印结构) + 12 路 MG996R 舵机"] --> MainRepo["GitLab 主仓库 (custom_robots/spotmicroai) 与 ReadTheDocs"]
    Design --> Forks["GitHub 旧仓与个人分支 (FlorianWilk / SpotMicroESP32-Leika)"]
    MainRepo --> Ctrl["控制器选型 (Jetson Nano / Raspberry Pi 4 + PCA9685)"]
    Forks --> Ctrl
    Ctrl --> Software["控制与仿真 (解析 3-DoF IK / PyBullet Bezier + ARS / ROS)"]
```

## 工程实践

- 选实现时先确认维护状态：版本分散，建议从 [SpotMicroAI 官方文档](https://spotmicroai.readthedocs.io/en/latest/) 与 GitLab 主仓库入口核对 BOM（12×MG996R、PCA9685、Jetson Nano/RPi4、7.4V 供电等）及各子仓分支状态。
- PyBullet 仿真可先核对 `spot_bullet/src/env_tester.py` 与 `spot_ars_eval.py` 的高度场及参数随机化配置；若转到个人衍生仓（如 ESP32/ROS2），须单独核对其引脚与通信协议。

### 源码运行时序图

**不适用**：本页整理 SpotMicro 与衍生四足/双足项目硬件/文档生态，当前来源侧重社区组装文档与多仓库概览，未锁定单一标准可运行代码入口。

## 局限与风险

- 社区分叉众多且部分旧仓库已停止活跃维护；GitLab 主站（`gitlab.com/custom_robots/spotmicroai`）受人机验证保护未能自动拉取源码逐行核对，本页硬件与仿真入口依据官方 ReadTheDocs 文档与 GitHub 迁移仓 README 整理。
- 仓库迁移、分叉和许可证以官方当前状态为准；未作实机组装或仿真运行验证。

## 关联页面

- [quadruped-robot](./quadruped-robot.md)
- [open-quadruped](./open-quadruped.md)
- [mini-pupper](./mini-pupper.md)
- [机器人开源项目 18 例（微信 GitHubStore）索引](../overview/robot-open-source-wechat-githubstore-18-projects.md)
- [Locomotion](../tasks/locomotion.md)：SpotMicro 是社区开源的 12 舵机四足机器人入门平台，常用于学习与验证基础四足步态与移动控制。
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md)：社区衍生分支常将 SpotMicro 接入物理仿真环境，用于练习和验证四足机器人的强化学习步态控制方法。

## 推荐继续阅读

- [SpotMicroAI GitLab](https://gitlab.com/custom_robots/spotmicroai)

## 参考来源

- [spotmicroai_docs.md](../../sources/sites/spotmicroai_docs.md)
- [wechat_githubstore_18_open_source_robot_projects.md](../../sources/blogs/wechat_githubstore_18_open_source_robot_projects.md)
