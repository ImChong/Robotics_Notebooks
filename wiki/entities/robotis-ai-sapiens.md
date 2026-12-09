---
type: entity
tags: [robotis, ai-sapiens, humanoid, ros2, physical-ai, open-source]
status: complete
updated: 2026-12-09
summary: "ROBOTIS AI Sapiens K1 官方 ROS 2 包 ai_sapiens：描述、bringup、关节组阻抗控制器与 RC broadcaster；对接 Physical AI Tools 与运动重定向资产。"
related:
  - ./robotis.md
  - ./robotis-ai-worker.md
  - ./robotis-physical-ai-tools.md
  - ./robotis-op3.md
  - ./robotis-thormang3.md
  - ./unitree-g1.md
  - ../tasks/locomotion.md
  - ../overview/hub-motion-retargeting.md
  - ../overview/robotis-humanoid-skills-nvidia-stack-technology-map.md
  - ../methods/beyondmimic.md
  - ../entities/newton-physics.md
original:
  - ../../sources/repos/ai_sapiens.md
sources:
  - ../../sources/repos/ai_sapiens.md
  - ../../sources/blogs/wechat_human_five_robotis_humanoid_skills_nvidia_stack_2026-09-28.md
---

# ROBOTIS AI Sapiens（ai_sapiens）

**AI Sapiens** 是 ROBOTIS 的 **开源人形** 产品线（K1）；官方 ROS 2 软件入口为 [`ROBOTIS-GIT/ai_sapiens`](https://github.com/ROBOTIS-GIT/ai_sapiens)（~21★，Apache-2.0）。产品页与文档：[ecosystem-aisapiens](https://www.robotis.com/en/product/ecosystem-aisapiens.php) · [docs 简介](https://docs.robotis.com/docs/systems/aisapiens/introduction)。

## 一句话定义

为 AI Sapiens **K1** 提供 ROS 2 **描述、bringup（`k1.launch.py`）、关节组阻抗控制与遥控广播**，作为人形侧 Physical AI / 重定向消费的官方软件锚点（相对半人形 [AI Worker](./robotis-ai-worker.md)）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| K1 | AI Sapiens K1 | 当前开源包主型号 / rev1、rev2、rev3 模型 |
| ROS 2 | Robot Operating System 2 | 本仓中间件 |
| Impedance | Impedance Control | `joint_group_impedance_controller` |
| RC | Remote Control | `ai_sapiens_rc_broadcaster` |
| URDF | Unified Robot Description Format | 描述与重定向资产来源 |

## 为什么重要

- **ROBOTIS 人形开源软件入口**：与历史 [OP3](./robotis-op3.md) / [THORMANG3](./robotis-thormang3.md) 教育/研究人形形成世代对照。
- **重定向生态接入**：[`soma-retargeter`](https://github.com/ROBOTIS-GIT/soma-retargeter) 子模块拉取本仓 URDF/STL，作人形目标之一（与 Unitree G1 目标并列演进）。
- **Physical AI 叙事对齐**：README 同样指向 Tools、MuJoCo menagerie、HF 与 Docker，便于和 AI Worker 共用工具链习惯。

## 核心原理

| 包 | 角色 |
|----|------|
| `ai_sapiens` | 元包 |
| `ai_sapiens_bringup` | `config/k1_rev1`、`launch/k1.launch.py` |
| `ai_sapiens_joint_group_impedance_controller` | 关节组阻抗插件 |
| `ai_sapiens_rc_broadcaster` | 遥控相关广播 |
| `ai_sapiens_ci.repos` | CI / 依赖锁定 |

## 工程实践

1. 按实机标签选择模型。固定提交 4e5a39a 的两个 bringup launch 默认 `k1_rev3`，根 README 的 rev2 默认值说明已落后，不能据此判断启动行为。
2. 按仓库 CI/README 用 colcon 构建；先 bringup 再接 [physical_ai_tools](./robotis-physical-ai-tools.md)。
3. 运动数据：关注组织内 `soma-retargeter`（SOMA BVH → 机器人 CSV）及 [运动重定向 hub](../overview/hub-motion-retargeting.md)。
4. 与 [AI Worker](./robotis-ai-worker.md) 选型：操作/移动操作半人形 vs 全身人形 K1——软件仓与控制器插件不互通。
5. 仿真资产：以 menagerie / 文档当前列表为准（人形资产可能滞后于 FFW/OMY）。
6. **全身技能 pipeline（ROBOTIS 真机案例，2026-09）**：Kimodo/GEM-X 等 → SOMA → SOMA Retargeter → [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) + [BeyondMimic](../methods/beyondmimic.md)（文内 **4096** 并行 K1、**50 Hz** 策略）；导出 `policy.onnx` + `sim2real.yaml` 在 **Jetson Orin NX** 上以 **DYNAMIXEL-Q 阻抗** 闭环。Sim2Real 上报告 **Newton** 物理后端相对默认 PhysX 更利于真机平衡；细节见 [Humanoid Skills 技术地图](../overview/robotis-humanoid-skills-nvidia-stack-technology-map.md)。

## 局限与风险

- **开源状态：已开源**（Apache-2.0）；仓库较新，公开 RL/IL 任务密度低于 `cyclo_lab` 对 OMY/FFW 的覆盖。
- **生态成熟度**：社区教程与第三方集成仍少于 TurtleBot3 / Unitree G1；以官方 docs 与 Discord 为准。
- **安全**：阻抗与遥控使能前遵循产品安全手册；本 wiki 不替代厂商操作规程。

## 源码运行时序图

范围：固定 [4e5a39a](https://github.com/ROBOTIS-GIT/ai_sapiens/tree/4e5a39a03630d2328d2bfb94a2ccb3821a55e2ce) 的 MuJoCo 启动文件，默认模型取代码中的 rev3，不沿用根 README 较旧的 rev2 说明。以下为静态核查，不代表本次运行仿真或连接真机。

```mermaid
sequenceDiagram
    autonumber
    participant Launch as k1_mujoco.launch.py
    participant Xacro as k1.urdf.xacro
    participant CM as ros2_control_node
    participant SP as controller_manager spawner
    participant RSP as robot_state_publisher
    Launch->>Xacro: 展开所选修订模型并选择 MuJoCo 模式
    Xacro-->>Launch: robot_description
    Launch->>CM: 机器人描述和基础控制器 YAML + 所选模型的安全配置
    Launch->>RSP: robot_description
    Launch->>SP: 创建关节状态与 IMU 广播
    SP->>CM: 启动状态和 IMU 广播器
    Launch->>SP: 创建阻抗控制器与安全控制器组
    SP->>CM: 同组激活阻抗控制与安全控制
    opt 选择可视化
        SP-->>Launch: 广播器 spawner 退出后启动 RViz
    end
```

## 关联页面

- [腿足运动控制](../tasks/locomotion.md) — 从开源关节控制与动作重定向入口理解平台的运动任务。
- [ROBOTIS hub](./robotis.md) · [AI Worker](./robotis-ai-worker.md)
- [Humanoid Skills × NVIDIA 栈技术地图](../overview/robotis-humanoid-skills-nvidia-stack-technology-map.md)
- [Physical AI Tools](./robotis-physical-ai-tools.md)
- [OP3](./robotis-op3.md) · [THORMANG3](./robotis-thormang3.md)
- [Unitree G1（对照）](./unitree-g1.md)
- [运动重定向 hub](../overview/hub-motion-retargeting.md)

## 参考来源

- [sources/repos/ai_sapiens.md](../../sources/repos/ai_sapiens.md)
- [human five · Humanoid Skills（ROBOTIS K1 全身 pipeline）](../../sources/blogs/wechat_human_five_robotis_humanoid_skills_nvidia_stack_2026-09-28.md)
- 上游：<https://github.com/ROBOTIS-GIT/ai_sapiens>
- 源码核对（2026-12-09）：ROBOTIS-GIT/ai_sapiens@4e5a39a，launch 与模型配置路径静态核查，未运行代码。

## 推荐继续阅读

- [AI Sapiens 文档](https://docs.robotis.com/docs/systems/aisapiens/introduction)
- [soma-retargeter](https://github.com/ROBOTIS-GIT/soma-retargeter)
