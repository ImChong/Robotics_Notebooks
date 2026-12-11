---
type: entity
tags: [humanoid, hardware, open-source, tienkung, x-humanoid]
status: complete
updated: 2026-12-11
related:
  - ./x-humanoid.md
  - ./humanoid-robot.md
  - ./open-source-humanoid-hardware.md
  - ./openloong.md
  - ./paper-notebook-dpl-depth-only-perceptive-humanoid-locomotion-vi.md
  - ../overview/robot-open-source-wechat-issue01-curator.md
sources:
  - ../../sources/repos/deploy-tienkung.md
  - ../../sources/sites/x-humanoid.md
  - ../../sources/sites/x-humanoid-opensource-cloud.md
  - ../../sources/repos/open-x-humanoid.md
  - ../../sources/blogs/wechat_jixie_robot_open_source_treasury_issue01_10_robots.md
  - ../../sources/papers/dpl_arxiv_2510_07152.md
  - ../../sources/repos/tienkung-lab.md
  - ./tienkung-lab.md
summary: "北京人形机器人创新中心「天工」Lite/Pro：URDF、STEP、ROS、SDK 与二次开发说明分散在门户站与 TienKung_Docs 仓库，需分清主入口。"
original:
  - ../../sources/repos/deploy-tienkung.md
---

# 天工 Lite / Pro（开源人形）

## 一句话定义

**天工（TienKung）** Lite / Pro 是**北京人形机器人创新中心（[X-Humanoid](./x-humanoid.md)）**推动的开源人形母平台：云端文档总览、[官网开源页](https://x-humanoid.com/opensource.html) 与 GitHub **[Open-X-Humanoid/TienKung_Docs](https://github.com/Open-X-Humanoid/TienKung_Docs)** 并行分发 URDF、STEP、手册与 SDK。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| URDF | Unified Robot Description Format | Lite/Pro 机器人描述与 mesh |
| SDK | Software Development Kit | 电机 / IMU / 力觉 / 相机接口 |
| ROS | Robot Operating System | 底层 `body_control` 等软件系统 |
| DoF | Degrees of Freedom | 文档称 Lite≈20、Pro 最多≈42 |
| STL | Stereolithography | URDF 配套网格文件格式 |

## 为什么重要

- **「中心制」分发**：结构、电气、ROS、SDK 与上层算法资料并行更新，读者需固定一个「跟踪主分支」的习惯；机构总览见 [X-Humanoid](./x-humanoid.md)。
- **与 ROS / IsaacLab 生态衔接**：底层 ROS 软件系统 + [TienKung-Lab](https://github.com/Open-X-Humanoid/TienKung-Lab) 运控栈；实际部署请核对发行版与支持矩阵。

## 开源入口

| 类型 | 链接 |
|------|------|
| 机构 hub | [X-Humanoid（北京人形）](./x-humanoid.md) |
| 开源门户（文档中心） | [opensource.x-humanoid-cloud.com 文档](https://opensource.x-humanoid-cloud.com/plugin.php?id=zhanmishu_doc:index) |
| 开源资料页 | [x-humanoid.com/opensource.html](https://x-humanoid.com/opensource.html) |
| 文档仓库 | [Open-X-Humanoid/TienKung_Docs](https://github.com/Open-X-Humanoid/TienKung_Docs) |
| URDF / ROS | [TienKung_URDF](https://github.com/Open-X-Humanoid/TienKung_URDF)、[TienKung_ROS](https://github.com/Open-X-Humanoid/TienKung_ROS) |
| 运控训练 | [TienKung-Lab](./tienkung-lab.md) |
| 真机部署 | [Deploy_Tienkung](https://github.com/Open-X-Humanoid/Deploy_Tienkung) |

## 核心原理（文档侧规格摘录）

社区文档中心对两档本体的公开描述（以页面当日为准）：

| 版本 | 文档要点 |
|------|----------|
| **Lite** | 约 **20 DoF**（单臂 4 + 单腿 6 等）；约 **6 km/h** 奔跑；避障 / 上下坡 / 抗冲击；SDK 侧重电机与 IMU |
| **Pro** | 头 3 DoF、单臂 7 DoF；整机最多约 **42 DoF**；SDK 含六维力、IMU、相机接口 |

官网开源页并列发布：Lite/Pro **URDF**、**STEP 结构图纸**、用户手册、SDK 与基于 ROS 的软件系统（`body_control`、`robot_description`、`usb_sbus` 等）。

## 机制与架构图

```mermaid
flowchart TD
    Hub["分发入口 (官网开源页 / 云端文档中心 / TienKung_Docs)"] --> Assets["Lite (约 20 DoF) / Pro (约 42 DoF) 资料 (URDF / STEP / 手册)"]
    Assets --> Sim["仿真与 ROS 控制 (TienKung_URDF + TienKung_ROS)"]
    Assets --> RL["RL 运控训练 (TienKung-Lab: Isaac Sim 4.5 / Lab 2.1)"]
    Sim --> Deploy["真机部署 (SDK + Deploy_Tienkung / 天工 3.0 xhumanoid_sdk)"]
    RL --> Deploy
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as rl.launch.py
  participant B as 组件容器
  participant C as RLControlNewPlugin
  participant D as 状态订阅
  participant E as 命令发布
  A->>B: 解析配置并加载插件
  B->>C: 创建控制组件
  C->>D: 订阅肢体状态与 IMU
  D->>C: 回调更新反馈
  C->>C: 周期执行 rlControl
  C->>E: 发布肢体命令
```

以 Deploy_Tienkung 的 ROS 2 控制插件为例。

> 核对依据（2026-12-07）：[`Open-X-Humanoid/Deploy_Tienkung@1f2b8b80`](https://github.com/Open-X-Humanoid/Deploy_Tienkung/tree/1f2b8b8071398d65bc2b085570b2520449b633e9) 的 [`rl_control_new/README.md`](https://github.com/Open-X-Humanoid/Deploy_Tienkung/blob/1f2b8b8071398d65bc2b085570b2520449b633e9/rl_control_new/README.md)、[`rl_control_new/launch/rl.launch.py`](https://github.com/Open-X-Humanoid/Deploy_Tienkung/blob/1f2b8b8071398d65bc2b085570b2520449b633e9/rl_control_new/launch/rl.launch.py)、[`rl_control_new/src/plugins/rl_control_new/src/RLControlNewPlugin.cpp`](https://github.com/Open-X-Humanoid/Deploy_Tienkung/blob/1f2b8b8071398d65bc2b085570b2520449b633e9/rl_control_new/src/plugins/rl_control_new/src/RLControlNewPlugin.cpp)。

## 工程实践

1. 先读 [文档中心](https://opensource.x-humanoid-cloud.com/plugin.php?id=zhanmishu_doc:index) 或 `TienKung_Docs` 对应 Lite/Pro PDF，再下载 URDF/STEP。
2. 仿真规划：用 `TienKung_URDF` 进 ROS/Gazebo；RL 运控走 `TienKung-Lab`（Isaac Sim 4.5 / Lab 2.1）。
3. 真机：按手册接 SDK；策略部署参考 `Deploy_Tienkung`；**天工 3.0** 另见 [xhumanoid_sdk](https://github.com/Open-X-Humanoid/xhumanoid_sdk)（ROS 2 Jazzy）。

## 局限与风险

- 入口分散（官网 ZIP、社区文档、多 GitHub 仓）；版本号（2.0 / 3.0 / Lite / Pro）易混。
- 微信策展网盘链接可能失效——以官方 GitHub / 文档中心为准。
- 制造与真机采购门槛远高于桌面 DIY 人形；「开源资料」不等于可低成本整机复刻。

## 关联页面

- [Humanoid Locomotion (人形机器人移动)](../tasks/humanoid-locomotion.md) — Lite/Pro 的自由度与传感配置不同，应分别验证步态、受扰和地形通过性。
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md) — TienKung-Lab 与部署仓分工不同，训练模型、SDK 和硬件变体须成套核对。

- [X-Humanoid（北京人形机器人创新中心）](./x-humanoid.md)
- [DPL（单深度感知行走，TienKung Ultra）](./paper-notebook-dpl-depth-only-perceptive-humanoid-locomotion-vi.md)
- [人形机器人](./humanoid-robot.md)
- [开源人形硬件方案对比](./open-source-humanoid-hardware.md)
- [OpenLoong（青龙·公版机）](./openloong.md)
- [机器人开源宝库（微信策展第01期）索引](../overview/robot-open-source-wechat-issue01-curator.md)

## 推荐继续阅读

- [TienKung_Docs 仓库](https://github.com/Open-X-Humanoid/TienKung_Docs)
- [TienKung-Lab](https://github.com/Open-X-Humanoid/TienKung-Lab)
- [Open-X-Humanoid 组织](https://github.com/Open-X-Humanoid)

## 参考来源

- [天工 ROS 2 部署源码](../../sources/repos/deploy-tienkung.md)

- [TienKung-Lab 源码归档](../../sources/repos/tienkung-lab.md)（<https://github.com/Open-X-Humanoid/TienKung-Lab>）

- [sources/sites/x-humanoid.md](../../sources/sites/x-humanoid.md)
- [sources/sites/x-humanoid-opensource-cloud.md](../../sources/sites/x-humanoid-opensource-cloud.md)
- [sources/repos/open-x-humanoid.md](../../sources/repos/open-x-humanoid.md)
- [wechat_jixie_robot_open_source_treasury_issue01_10_robots.md](../../sources/blogs/wechat_jixie_robot_open_source_treasury_issue01_10_robots.md)
