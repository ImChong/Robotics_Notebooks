---
type: entity
tags: [repo, unitree, unitreerobotics, biped, open-hardware, education]
status: complete
updated: 2026-12-10
code: https://github.com/unitreerobotics/Qmini
original:
  - ../../sources/repos/Qmini.md
related:
  - ./unitree.md
  - ../tasks/locomotion.md
  - ../methods/reinforcement-learning.md
  - ../overview/open-source-buildable-humanoids-19-technology-map.md
sources:
  - ../../sources/repos/Qmini.md
  - ../../sources/repos/unitree.md
  - ../../sources/blogs/wechat_githubstore_19_buildable_open_source_humanoids_2026-11-02.md
summary: "Qmini 是宇树开源的低成本 3D 打印双足机器人平台：BOM、STEP、URDF 与 DIY 文档齐全，默认参考树莓派 4B，11 个 Unitree 8010 电机（10 腿部 + 1 颈部扩展）；RL 仿真训练软件栈在 vsislab/RoboTamer4Qmini。"
---

# Qmini

**Qmini** 是宇树（Unitree）开源的低成本、全 3D 打印双足机器人项目：强调模块化组装、一站式零件清单与可编程扩展接口（原网页摘要曾误作四足，经核对 `unitreerobotics/Qmini` 英文 README 与 `Qmini_DIY.pdf` 确认实为双足平台）。

## 一句话定义

「乐高式」可组装开源双足机器人——硬件 BOM + 机械 STEP + URDF，配合配套 RL 仓库 `RoboTamer4Qmini` 快速上手双足动态步态实验。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BOM | Bill of Materials | 物料清单 |
| STEP | STEP CAD format | 机械零件格式 |
| URDF | Unified Robot Description Format | 机器人描述 |
| DIY | Do It Yourself | 自行组装 |
| STEM | Science Technology Engineering Math | 教育场景 |
| RL | Reinforcement Learning | 可选算法层 |

## 为什么重要

- 降低「买整机才能做双足步态实验」的门槛；适合课程与原型。
- 使用与商业平台同源的 **Unitree 8010** 电机体验，利于迁移到更大机型。
- 在组织仓中社区热度高（星标显著），是硬件开源叙事的代表节点。

## 核心原理

| 开源面 | 内容 |
|--------|------|
| 硬件 | 完整 BOM、电气框图、DIY PDF |
| 机械 | 全零件 STEP、装配 SOP；结构可 3D 打印 |
| 软件 | `urdf/Qmini.urdf`；核心栈指向 [RoboTamer4Qmini](https://github.com/vsislab/RoboTamer4Qmini) |

**驱动**：11 个 8010 电机——10 个主运动，1 个颈部预留扩展。控制板默认参考 **Raspberry Pi 4 Model B**，可替换。

## 工程实践

1. 按 BOM 采购/打印零件；组装约 3–5 小时量级（上游表述）。
2. 加载 URDF 做仿真或可视化。
3. 软件跟 `RoboTamer4Qmini` 文档，而不是假设本仓自含完整 RL 训练。

> 注：`unitree_actuator_sdk` 等电机调试工具见 sources 归档；不另建重复 wiki 页，需要时从 [unitree_sdk2](./unitree-sdk2.md) 周边说明进入。

## 机制与架构图

```mermaid
flowchart LR
    A["开源硬件与机械 (BOM / STEP / 3D 打印)"] --> B["Qmini 整机 (11x Unitree 8010 + Pi 4B)"]
    B --> C["URDF 描述 (urdf/Qmini.urdf)"]
    C --> D["外部控制与 RL 栈 (RoboTamer4Qmini)"]
```

## 源码运行时序图

`unitreerobotics/Qmini`（提交 `f6f3fef`）本身为纯硬件/CAD/URDF 资料仓；基于其 README 指定的核心软件栈 [`vsislab/RoboTamer4Qmini`](https://github.com/vsislab/RoboTamer4Qmini)（核对提交 `1aed648`）入口 `train.py`、`play.py` 与 `env/legged_robot.py` 整理：

```mermaid
sequenceDiagram
    participant CLI as train.py / play.py
    participant Sim as env/legged_robot.py (LeggedRobotEnv)
    participant Task as GymEnvWrapper & Task (BIRL / NullTask)
    participant RL as rl/alg/PPO (Actor + Critic)

    CLI->>Sim: parse_sim_params() 加载 Qmini URDF 与仿真参数
    CLI->>Task: GymEnvWrapper(env, task) 封装观测历史与动作限幅
    alt train.py 训练阶段
        loop iteration in 1..max_iterations
            loop num_steps_per_env
                CLI->>RL: alg.act(obs, cri_obs) 采样双足关节目标
                CLI->>Task: gym_env.step(act) 推进仿真并返回奖惩与 done
                CLI->>RL: process_env_step() 写入 rollout 存储
            end
            CLI->>RL: compute_returns() -> alg.update() 更新 PPO 策略并导出 checkpoint
        end
    else play.py / export_pt2onnx.py 评测与部署
        CLI->>Task: 加载策略权重执行闭环 rollout（支持导出 ONNX 部署）
    end
```

## 局限与风险

- 本仓偏硬件与入门软件入口，**不等于**官方 Go2 RL 部署栈。
- 3D 打印公差与电机标定会影响落地步态，需独立做系统辨识。
- 配套软件在外部仓库，版本需自行钉扎。

## 关联页面

- [Unitree](./unitree.md) · [unitree_sdk2](./unitree-sdk2.md)
- [Locomotion](../tasks/locomotion.md) · [Reinforcement Learning](../methods/reinforcement-learning.md)
- [Robot Model Description and Asset Integration · 机器人模型描述与资产接入](../methods/robot-model-description-workflow.md)：对照 Qmini 提供的全零件 STEP、BOM 与 URDF 模型资产接入流程，完成仿真加载与外部控制栈衔接。

## 参考来源

- [sources/repos/Qmini.md](../../sources/repos/Qmini.md)
- 上游：<https://github.com/unitreerobotics/Qmini>

## 推荐继续阅读

- RoboTamer4Qmini：<https://github.com/vsislab/RoboTamer4Qmini>
- Unitree Qmini 官方仓：<https://github.com/unitreerobotics/Qmini>

## 结论

**Qmini 通过全 3D 打印结构、11 颗 Unitree 8010 电机与完整 BOM/STEP/URDF 资料降低了开源双足硬件门槛，控制算法则依托独立的 `RoboTamer4Qmini`（PPO + LeggedRobotEnv）仓库实现仿真训练与 ONNX 导出。**

- 打印与装配前务必按 `Qmini_DIY.pdf` 表 1.1.1 校准各结构件填充密度与碳纤耗材选型（如侧摆连接件需 PLA-CF/PETG-CF）；
- 算法训练与仿真部署请直接对接 `vsislab/RoboTamer4Qmini` 的 `train.py` / `export_pt2onnx.py` 链路，主硬件仓仅提供硬件设计与 URDF。

