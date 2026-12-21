---

type: entity
project: https://tonyzhaozh.github.io/aloha/
code: https://github.com/tonyzhaozh/aloha
status: complete
title: ALOHA (双臂遥操作硬件)
tags: [hardware, teleoperation, dual-arm, dataset-collection, deepmind, stanford, google]
original:
  - ../../sources/papers/aloha_act_reading_arxiv_2304_13705_reading_teleop.md
  - ../../sources/repos/aloha.md
sources:
  - ../../sources/repos/aloha.md
summary: "ALOHA 是 Tony Z. Zhao 等研究者提出的低成本、开源双臂遥操作硬件系统，与 ACT 配套；原始项目与后续 ALOHA 2 应区分。"
updated: 2026-11-22
---

# ALOHA (双臂遥操作硬件)

**ALOHA** (A Low-cost Open-source Hardware System for Bimanual Teleoperation) 是 Tony Z. Zhao、Vikash Kumar、Sergey Levine、Chelsea Finn 提出的低成本、开源双臂遥操作硬件系统，原始论文作者单位涉及 Stanford / UC Berkeley / Meta，不能与 Google DeepMind 后续的 ALOHA 2 混同。它常用于双臂精细操作（Fine Manipulation）的演示采集；作者与硬件范围见 [ALOHA / ACT 原文归档](../../sources/papers/aloha_act_reading_arxiv_2304_13705_reading_teleop.md)。

## 一句话定义

ALOHA 是 Zhao 等提出的低成本开源双臂遥操作硬件（主从臂 + 多相机），是 ACT 示范采集的原生硬件底座。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |
| ACT | Action Chunking Transformer | 预测动作块的序列模型架构，常与 ALOHA 配套 |
| 6DoF | Six Degrees of Freedom | 物体位姿（位置+朝向）级的抓取/操作表示 |
| AI | Artificial Intelligence | 人工智能 |

## 为什么重要？

在 [imitation-learning](../methods/imitation-learning.md) 中，演示数据的质量决定了策略的上限。ALOHA 的贡献在于：
- **民主化硬件**：通过使用低成本的电机（ViperX 机械臂），将双臂遥操作系统的成本降低到了数万美元量级。
- **开源生态**：提供了从机械设计图纸到控制代码的全套开源方案。
- **高频交互**：配合 [action-chunking](../methods/action-chunking.md) (ACT) 算法，ALOHA 证明了即使是低成本硬件也能完成拉拉链、炒菜等极高难度的动作。

## 核心原理（核心组成）

- **Master 机械臂**：操作员手持的小型机械臂，用于输入指令。
- **Follower 机械臂**：实际执行任务的机器人手臂（通常是 ViperX 300 6DOF）。
- **相机阵列**：通常配备 4 个高清摄像头，提供多视角视觉输入。

## 与其他系统的关系

- **算法搭档**：它是 [action-chunking](../methods/action-chunking.md) (ACT) 算法的官方硬件底座。
- **仿真对应**：[robotwin](robotwin.md) 2.0 等平台常提供 ALOHA 的仿真版本以进行数据增强。
- **进阶版本**：[ALOHA 2](./aloha-2.md)（D405 四相机、开源硬件 2.0、Menagerie SysID 工位）；另有 Mobile ALOHA（移动底盘）等分支。
- **机体共设计验证**：[Transformer Transformer](paper-transformer-transformer.md) 在 ALOHA 上对抛布轨迹做运动条件机体优化，真机制造后跟踪误差约 −73%、峰值关节速度约 −30%；论文未指定为 ALOHA 2，且只报告一次对比，未给重复次数或方差。

## 数据速查

- **模态：** 多视角 RGB（约 4 路相机）+ 双臂关节位置/动作（ACT 本体接口），无深度/力矩通道。
- **重定向就绪度：** 数据绑定 ALOHA / ViperX 双臂形态；迁移到其他机器人需重定向或按目标本体重新采集。

## 工程实践

- 用 Master 臂直接关节映射驱动 Follower 臂（无需逆运动学求解），同步记录多路 RGB 与双臂关节位置作为示范。
- 示范数据直接对接 [action-chunking](../methods/action-chunking.md)（ACT）训练；迁移到其他本体需重定向或重新采集。
- 要仿真数据增强可使用 [robotwin](robotwin.md) 提供的 ALOHA 仿真版本。

## 机制与架构图

```mermaid
flowchart LR
  Op["操作员"] --> Master["Master 机械臂（输入指令）"]
  Master -->|"直接关节映射（无需逆运动学）"| Follower["Follower 机械臂（ViperX 300 6DOF）"]
  Follower --> Task["双臂精细操作任务"]
  Cam["相机阵列（约 4 路高清 RGB）"] --> Data["同步示范记录（多视角 RGB + 双臂关节位置）"]
  Follower --> Data
  Data --> ACT["ACT（Action Chunking Transformer）策略训练"]
  Sim["RoboTwin 2.0（ALOHA 仿真版本）"] -->|"仿真数据增强"| ACT
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant Op as 操作员
  participant Run as aloha_scripts/one_side_teleop.py / record_episodes.py
  participant Master as InterbotixManipulatorXS (Master Arm)
  participant Puppet as InterbotixManipulatorXS (Follower Arm)
  participant Env as real_env.py (RealEnv + ImageRecorder)
  participant HDF5 as episode_*.hdf5

  Op->>Run: prep_robots() 初始化力矩与操作模式并归位
  Run->>Master: disable gripper torque，等待 press_to_start() 闭合阈值
  loop 控制周期 DT (50 Hz)
    Run->>Master: get_arm_joint_positions() / get_arm_gripper_positions()
    Run->>Run: MASTER2PUPPET_JOINT_FN 映射夹爪角并透传臂关节角
    Run->>Puppet: set_joint_positions() + set_single_command("gripper", ...)
    Env->>Puppet: step(action) 读取状态与 4 路相机图像
    Run->>HDF5: record_episodes.py 同步写入 qpos/qvel/action 与观测
  end
```

> 源码依据：[`tonyzhaozh/aloha@06369f03`](https://github.com/tonyzhaozh/aloha/tree/06369f03cd8e0a47e16d3a90167853fd33af7557) `aloha_scripts/one_side_teleop.py`（`prep_robots`、`press_to_start`、`teleop`）、`aloha_scripts/record_episodes.py` 与 `aloha_scripts/real_env.py`（来源归档见 [`sources/repos/aloha.md`](../../sources/repos/aloha.md)）。

## 局限与风险

- 硬件参数与成本以 [原文通读归档](../../sources/papers/aloha_act_reading_arxiv_2304_13705_reading_teleop.md) 为准；ALOHA 2 与 Mobile ALOHA 未纳入该次通读。
- 数据无深度 / 力矩通道，数据绑定 ViperX 双臂形态。
- 原始 ALOHA 与 Google DeepMind 的 [ALOHA 2](./aloha-2.md) 作者与硬件均不同，引用时需区分。

## 关联页面

- [双臂操作](../tasks/bimanual-manipulation.md) — ALOHA / ACT 任务语境
- [ALOHA 2](./aloha-2.md) — 增强硬件与仿真工位
- [遥操作](../tasks/teleoperation.md) — 数据采集与硬件谱系
- [Transformer Transformer](paper-transformer-transformer.md) — ALOHA 抛布机体共设计真机验证
- [χ₀ / kai0](paper-kai0.md) — 两套协作双臂（ALOHA 系布局；Piper / ARX X5）上的长时程服装操作

## 参考来源
- [ALOHA 官方代码仓库归档](../../sources/repos/aloha.md)
- [Embodied-AI-Guide](../../sources/repos/embodied-ai-guide.md)
- [ALOHA 2 项目页归档](../../sources/sites/aloha-2-github-io.md)
- [ALOHA Project Page](https://tonyzhaozh.github.io/aloha/)
- [Transformer Transformer 论文摘录](../../sources/papers/transformer_transformer_arxiv_2607_25798.md) — ALOHA cloth flinging 共设计结果及旧页面名称纠正
- [ALOHA / ACT 原文归档](../../sources/papers/aloha_act_reading_arxiv_2304_13705_reading_teleop.md) — 原始作者、硬件与示范采集接口
- [χ₀ / kai0 论文摘录](../../sources/papers/chi0_kai0_arxiv_2602_09021.md) — 双臂协同服装操作硬件布局

## 推荐继续阅读

- [ALOHA 2](./aloha-2.md)
- [Action Chunking](../methods/action-chunking.md)
- [遥操作](../tasks/teleoperation.md)
