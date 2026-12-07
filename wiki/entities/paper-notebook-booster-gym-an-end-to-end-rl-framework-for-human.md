---

type: entity
tags: [paper, humanoid-paper-notebooks, booster]
status: complete
updated: 2026-12-07
arxiv: "2506.15132"
related:
  - ../overview/paper-notebook-category-05-locomotion.md
  - ../overview/humanoid-paper-notebooks-index.md
sources:
  - ../../sources/papers/humanoid_pnb_booster-gym-an-end-to-end-rl-framework-for-human.md
  - ../../sources/repos/booster_gym.md
summary: "Booster Gym 将 Isaac Gym 中的并行 PPO 训练、跨仿真验证和 Booster T1 真机部署连起来，并用域随机化及并联踝映射验证零样本迁移。"
original:
  - ../../sources/papers/humanoid_pnb_booster-gym-an-end-to-end-rl-framework-for-human.md
---

# Booster Gym

**Booster Gym: An End-to-End RL Framework for Humanoid Robot Locomotion** 提供从 Isaac Gym 并行训练、MuJoCo 复验到 Booster T1 真机部署的人形步行工作流。论文在 T1 上验证零样本迁移。

## 一句话定义

以 PPO 和域随机化训练人形机器人步行策略，再通过 Booster SDK 及虚拟串联关节到并联踝的转换部署。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

Booster Gym 给出从速度指令、关节位置策略到实机执行的端到端示例。它同时公开训练与部署框架，可用于对照仿真随机化是否覆盖真实硬件的延迟和动力学。

## 流程总览

```mermaid
flowchart TD
    DR["域随机化：本体动力学 / 执行器特性 / 环境条件<br/>另含推、踢等外部扰动"] --> ENV["Isaac Gym 并行仿真环境"]
    CMD["速度指令 (vx, vy, ωyaw)<br/>指令课程 + 随机站立指令"] --> OBS
    ENV --> OBS["Actor 观测：带噪本体感知 + 上一动作 + 步态周期"]
    ENV --> PRIV["Critic 观测：无噪观测 + 特权信息<br/>质量 / 质心 / 基座线速度 / 推力等"]
    OBS --> ACTOR["Actor 策略 π(a|o)"]
    ACTOR -->|"关节位置偏移 a_t，50 Hz"| QDES["q_des = q_0 + a_t"]
    QDES --> PD["电机侧 PD 控制器：τ = kp(q_des - q) - kd·q̇"]
    PD --> ENV
    ENV --> RW["奖励：跟踪 + 步态 + 正则项"]
    RW --> PPO["PPO 更新"]
    PRIV --> CRITIC["Critic 价值网络 V(s)"]
    CRITIC --> PPO
    PPO --> ACTOR
    ACTOR -.->|"导出 JIT 策略"| DEP["部署：Python 部署框架 + Booster Robotics SDK（DDS）"]
    DEP --> SP["串并联转换模块：虚拟串联关节 ↔ 并联踝机构"]
    SP --> ROBOT["Booster T1 真机，策略 50 Hz，电机 PD 内环"]
```

图依据：论文 §III-A/B/C/D（Fig. 2、Table I、Table II）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 05_Locomotion |
| 阅读状态 | 本页已按论文正文复核，另见 Paper Notebooks 的独立阅读进度 |
| 计划文件夹 | `papers/05_Locomotion/booster-gym-an-end-to-end-rl-framework-for-human` |
| arXiv | <https://arxiv.org/abs/2506.15132> |

## 实验与评测

- **真机任务（§IV-A/B）：** Booster T1 跟随全向速度指令，在草地、石路和斜坡等地形行走，并在脉冲和持续外力试验后恢复。
- **迁移验证（§IV-C）：** 论文对照 Isaac Gym、MuJoCo 和真机在 0.5 m/s 前进任务中的关节位置和速度。往返通信延迟约 9–12 ms，策略推理低于 1 ms，仿真训练中使用 0–20 ms 的感知到执行延迟随机化。

## 结论

域随机化、跨仿真对照及对并联踝具体执行链的支持，让同一策略可从训练转入 T1 部署。[RAVEN](./paper-raven-rl-adaptive-visibility-graph-mpc.md) 使用 Booster Gym 作为上层导航规划的低层移动底座。

## 与其他页面的关系

- 分类页：[paper-notebook-category-05-locomotion](../overview/paper-notebook-category-05-locomotion.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 命令行
  participant T as train.py
  participant R as Runner
  participant E as 仿真环境
  participant P as PPO 更新
  U->>T: 传入任务与覆盖参数
  T->>R: 创建 Runner 并启动训练
  R->>E: 下发动作并步进
  E->>R: 返回观测、奖励与终止信号
  R->>P: 用 rollout 样本更新策略
```

图覆盖 Booster Gym 并行仿真训练。入口按任务读取配置，可覆盖环境数、训练设备及 checkpoint。

> 核对依据（2026-12-07）：[`BoosterRobotics/booster_gym@da396a06`](https://github.com/BoosterRobotics/booster_gym/tree/da396a06d6eed99e2de72d7749c48ee8748950f9) 的 [`train.py`](https://github.com/BoosterRobotics/booster_gym/blob/da396a06d6eed99e2de72d7749c48ee8748950f9/train.py)、[`utils/runner.py`](https://github.com/BoosterRobotics/booster_gym/blob/da396a06d6eed99e2de72d7749c48ee8748950f9/utils/runner.py)。

## 工程实践

用对应任务配置记录仿真步长、策略频率、关节顺序和增益。配套验证部署模型与 Booster SDK 版本。

## 局限

实机实验使用 Booster T1，迁移时需重新核对动作空间、随机化和并联踝转换。

## 参考来源

- [Booster Gym 源码归档](../../sources/repos/booster_gym.md)（<https://github.com/BoosterRobotics/booster_gym>）

- [humanoid_pnb_booster-gym-an-end-to-end-rl-framework-for-human.md](../../sources/papers/humanoid_pnb_booster-gym-an-end-to-end-rl-framework-for-human.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- 论文：<https://arxiv.org/abs/2506.15132>
- [arXiv PDF](https://arxiv.org/pdf/2506.15132)：正文 §I–V

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。
- [腿足运动控制](../tasks/locomotion.md) — 延伸阅读，对照腿足移动任务。
- [RAVEN：RL 自适应可见图 + cf-MPC](./paper-raven-rl-adaptive-visibility-graph-mpc.md) — 真机导航栈以 Booster Gym 为底层 locomotion，上层接 DAVG-cfMPC

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- Hou et al., *RAVEN* ([arXiv:2607.15701](https://arxiv.org/abs/2607.15701)) — Booster Gym + RL-MPC 人形导航
