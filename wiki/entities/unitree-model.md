---
type: entity
tags: [repo, unitree, unitreerobotics, assets, usd, deprecated, isaac-lab]
status: complete
updated: 2026-12-09
related:
  - ./unitree.md
  - ./unitree-rl-lab.md
  - ./unitree-ros.md
  - ./unitree-mujoco.md
sources:
  - ../../sources/repos/unitree_model.md
  - ../../sources/repos/unitree.md
summary: "GitHub unitree_model 已官方 deprecated；后续机器人 3D/USD 模型更新以 Hugging Face unitreerobotics/unitree_model 为准。URDF 仍大量来自 unitree_ros。"
original:
  - ../../sources/repos/unitree_model.md
---

# unitree_model（已弃用 → Hugging Face）

GitHub 仓库 **unitree_model** 曾提供多仿真环境的 Unitree 3D 模型；上游 README 以醒目声明标注：**本仓库已 deprecated，未来更新发布在 Hugging Face**。

## 一句话定义

模型资产迁移指针页——新项目不要再把 GitHub `unitree_model` 当更新源，改用 HF 数据集，并按需从 `unitree_ros` 取 URDF。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| USD | Universal Scene Description | Isaac 常用资产格式 |
| URDF | Unified Robot Description Format | 来自 unitree_ros |
| HF | Hugging Face | 现行模型托管 |
| Isaac Sim | NVIDIA Isaac Sim | URDF→USD 导入常用工具 |
| MJCF | MuJoCo XML Format | 另见 unitree_mujoco 内模型 |
| RL | Reinforcement Learning | Lab 训练依赖正确资产路径 |

## 为什么重要

- 避免克隆过时 GitHub 仓导致 USD 与文档不一致。
- [`unitree_rl_lab`](./unitree-rl-lab.md) 明确可从 HF `unitree_model` 或 `unitree_ros` URDF 取资产。
- 本页存在的价值是 **迁移动线**，不是继续维护 GitHub 树。

## 核心原理

| 来源 | 用途 |
|------|------|
| HF [`unitreerobotics/unitree_model`](https://huggingface.co/datasets/unitreerobotics/unitree_model) | USD 等后续更新 |
| [`unitree_ros`](./unitree-ros.md) | URDF/xacro 描述 |
| [`unitree_mujoco`](./unitree-mujoco.md) 内 `unitree_robots/` | MJCF |

上游仍给出 Isaac Sim **Direct Import** URDF 建议（Movable Base、Stiffness、Force、Allow Self-Collision），因部分版本 Python 导入脚本有 bug。

```mermaid
flowchart LR
    OldGH["GitHub unitree_model (已 deprecated)"] -.->|"官方迁移指针"| HF["Hugging Face unitreerobotics/unitree_model (USD)"]
    URDF["unitree_ros (URDF / xacro)"] -->|"Direct Import (避开脚本 bug)"| Isaac["Isaac Sim / unitree_rl_lab (UNITREE_MODEL_DIR)"]
    HF --> Isaac
    MJ["unitree_mujoco (unitree_robots/ MJCF)"] --> MuJoCo["MuJoCo 仿真 (需人工对齐坐标与关节命名)"]
```

## 原文核对

旧仓已归档更新职责，作者指向 Hugging Face 数据集。Isaac Sim 4.5 的说明要求使用 Direct Import，并明确可动根、刚度驱动和自碰撞设置。

[官方资料核对与版本](../../sources/repos/unitree_model.md)

## 源码运行时序图

**不适用**。归档仓提供 URDF 等模型资产与第三方导入说明，运行入口属于所选的仿真器。后续资产发布迁至 Hugging Face。

> 核对依据（2026-12-09）：<https://github.com/unitreerobotics/unitree_model/tree/b6a8942b0803b6c137e58cef12beb4b03e4a2fa7>、<https://huggingface.co/datasets/unitreerobotics/unitree_model>。

## 工程实践

固定模型资产版本和导入器版本，在对接策略前验证关节顺序、根链接与碰撞行为。

1. `git clone https://huggingface.co/datasets/unitreerobotics/unitree_model`（或按 HF 网页指引）。
2. 在 `unitree_rl_lab` 中设置 `UNITREE_MODEL_DIR`。
3. 若仅需 URDF，克隆 `unitree_ros` 并设置 `UNITREE_ROS_DIR`。

## 局限与风险

- GitHub 仓内容可能冻结；发现不一致时以 HF 与 `unitree_ros` 为准。
- 坐标/关节命名跨 MuJoCo / Isaac / ROS 仍需人工对齐。

## 关联页面

- [unitree_rl_lab](./unitree-rl-lab.md)
- [unitree_ros](./unitree-ros.md)
- [unitree_mujoco](./unitree-mujoco.md)
- [Unitree](./unitree.md)
- [Robot Model Description and Asset Integration · 机器人模型描述与资产接入](../methods/robot-model-description-workflow.md)：指引宇树机器人 USD、URDF 与 MJCF 模型描述文件的当前官方托管位置及导入规范。
- [Robot Simulation Integration · 机器人仿真环境集成](../methods/robot-simulation-integration.md)：提供经过格式校验的机器人资产来源指引，用于在 Isaac Sim 与 MuJoCo 等仿真环境中完成模型接入。

## 参考来源

- [sources/repos/unitree_model.md](../../sources/repos/unitree_model.md)
- HF：<https://huggingface.co/datasets/unitreerobotics/unitree_model>
- 上游（deprecated）：<https://github.com/unitreerobotics/unitree_model>

## 推荐继续阅读

- Isaac Sim import_urdf 教程（版本号以上游链接为准）
