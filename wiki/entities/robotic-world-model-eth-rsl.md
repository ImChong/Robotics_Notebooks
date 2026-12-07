---

type: entity
tags: [world-models, model-based-rl, isaac-lab, anymal, eth-rsl, open-source, dynamics-model, offline-rl, eth]
status: complete
updated: 2026-12-07
related:
  - ../overview/wam-motion-control-five-paths.md
  - ../methods/model-based-rl.md
  - ../methods/generative-world-models.md
  - ./isaac-gym-isaac-lab.md
  - ./anymal.md
  - ../concepts/latent-imagination.md
  - ./paper-online-mbrl-robot-control.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_wam_motion_control_five_paths.md
  - ../../sources/repos/leggedrobotics_robotic_world_model.md
  - ../../sources/repos/leggedrobotics_robotic_world_model_lite.md
  - ../../sources/papers/online_mbrl_robot_control_arxiv_2510_18518.md
summary: "ETH RSL 的 Robotic World Model（RWM）与 Uncertainty-Aware RWM（RWM-U）：在 Isaac Lab 中联训神经动力学与 PPO，并支持在线或纯离线想象 rollout 训练模型基策略；Lite 仓剥离仿真仅保留离线管线与 Colab 入口。"
---

# Robotic World Model（ETH RSL：RWM / RWM-U）

**Robotic World Model（RWM）** 与 **Uncertainty-Aware RWM（RWM-U）** 是 ETH Zurich（RSL / LAS 等）开源的 **模型基强化学习（MBRL）** 路线：用 **集成循环神经网络** 拟合机器人 **状态–动作转移** 与若干 **特权监督头**（接触、终止、扩展量等），再在 **学习到的动力学** 上做 **自回归想象 rollout**，从中训练策略。官方提供 **Isaac Lab 完整扩展** 与 **无仿真器 Lite** 两仓，参考机器人为 **ANYmal D** 平地速度任务族。

## 一句话定义

把 **环境动力学** 显式学成 **可前滚的神经模拟器**，再让策略只在 **想象轨迹** 上优化——**RWM** 侧重与 **在线** 数据联训的鲁棒策略优化，**RWM-U** 用 **集成不确定性** 支撑 **纯离线** 模型基 RL 上真机。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Isaac Lab | NVIDIA Isaac Lab | 基于 Omniverse 的机器人学习训练框架 |
| PPO | Proximal Policy Optimization | 人形/足式 locomotion 中最常用的 on-policy 策略梯度算法 |
| MBRL | Model-Based Reinforcement Learning | 先学/用环境模型再规划或想象 rollout 的强化学习 |
| ANYmal | ANYbotics Quadruped | ANYbotics 的四足机器人研究平台 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| Isaac Gym | NVIDIA Isaac Gym | GPU 并行刚体仿真训练环境 |

## 为什么重要

- **把「世界模型」接到足式 RL 主流程：** 与像素级 [生成式世界模型](../methods/generative-world-models.md) 不同，这里的世界模型是 **低维状态空间动力学**，直接服务 **PPO / MBPO / MOPO** 式样本增广与策略训练。
- **在线 / 离线同一套表示：** 完整扩展中可先 **仿真内预训练动力学**，再选 **持续刷新模型（在线想象）** 或 **冻结模型 + 初始状态数据集（离线想象）**，与两篇 arXiv 论文叙事对齐。
- **工程可分层上手：** **Lite** 降低环境搭建成本（README 提供 Colab）；要 **预训练、可视化自回归、Isaac 内 play** 再走完整扩展。

## 核心结构

| 组件 | 作用 |
|------|------|
| **集成 RNN 动力学** | 多成员 **序列预测** 模型，输出下一状态分布及特权头；`ensemble_size` 等控制 **认知不确定性** 估计（RWM-U / MOPO 风格惩罚依赖此信号）。 |
| **历史窗口 + 多步前滚** | `history_horizon` 堆叠过去转移；`forecast_horizon`（或 `system_dynamics_forecast_horizon`）控制 **自回归展开** 深度。 |
| **想象环境** | 用动力学预测替换仿真步进，从模型输出 **重构策略观测与奖励**，形成 **纯模型 rollout**。 |
| **ANYmal D 参考任务** | README 以 **平地速度跟踪** 为主线的模板任务族（Pretrain / Finetune / Visualize / Play）。 |

### 流程总览（完整扩展）

```mermaid
flowchart TB
  subgraph sim [Isaac Lab 仿真]
    E[环境交互\nPPO 策略]
    D[经验缓冲]
  end
  subgraph dyn [神经动力学]
    M[集成 RNN\n状态 + 动作 -> 下一状态\n+ 特权头]
  end
  subgraph modes [策略训练分支]
    O[在线想象\nFinetune：仿真继续采数\n刷新或固定动力学]
    F[离线想象\nmodel_based/train\nCSV 初始状态\n静态动力学]
  end
  E --> D
  D --> M
  M --> O
  M --> F
  E --> O
```

**Lite 仓**对应上图中的 **「离线想象」** 子图：不包含左侧常规仿真闭环训练脚本，仅依赖 **预训练动力学权重** 与 **初始状态 CSV**。

## 双仓选型

| 维度 | [robotic_world_model](https://github.com/leggedrobotics/robotic_world_model)（完整） | [robotic_world_model_lite](https://github.com/leggedrobotics/robotic_world_model_lite)（Lite） |
|------|------|------|
| **仿真** | 依赖 **Isaac Lab**（README 徽章：Isaac Sim 4.5 / Lab 2.1 量级） | **无** |
| **动力学预训练** | ✅ `Pretrain` 任务 + `visualize.py` 自回归演示 | ❌ 使用内置 **`pretrain_rnn_ens.pt`** |
| **在线想象微调** | ✅ `Finetune` 任务 | ❌ |
| **离线想象训练** | ✅ `model_based/train.py` | ✅ `scripts/train.py` |
| **依赖** | 需安装 **leggedrobotics/rsl_rl_rwm** 替换默认 RSL-RL | Conda + `pip install -e .`（README） |
| **典型用途** | 论文级复现、可视化、与 Isaac 任务注册表联调 | 快速对齐 **离线 MBRL** 行为、Colab 体验 |

## 源码运行时序图

阶段二（想象训练）入口命令：`uv run isaaclab train --rl_library rsl_rl --task RoboticWorldModel-Velocity-Flat-AnymalD-Imagination --checkpoint src/robotic_world_model/assets/data/anymal_d/world_model.pt`；纯离线入口为 `uv run isaaclab -p scripts/train_offline.py --task RoboticWorldModel-Velocity-Flat-AnymalD-Imagination`。

```mermaid
sequenceDiagram
  autonumber
  participant CLI as isaaclab train
  participant Reg as 任务注册 anymal_d/__init__.py
  participant Run as OnPolicyRunner.learn
  participant Env as ManagerBasedRLEnv 仿真
  participant Alg as MBPOPPO
  participant Dyn as RecurrentDynamics
  participant Task as VelocityTrackingTask

  CLI->>Reg: 按任务名取 env_cfg 与 AnymalDFlatImaginationRunnerCfg
  CLI->>Run: 构建 runner 并加载 checkpoint 中的世界模型
  loop 每个学习迭代的 num_steps_per_env 步
    Run->>Alg: act(obs) 采样动作
    Run->>Env: step(actions) 仅少量仿真机器人
    Run->>Alg: process_env_step(obs, rewards, dones, extras)
    Alg->>Dyn: observe 与 advance 写入回放缓冲
  end
  Run->>Alg: update()
  Alg->>Dyn: compute_loss 拟合集成 RNN 并执行优化器步
  loop horizon 个想象步
    Alg->>Dyn: step(rollout, actions) 自回归预测下一状态
    Dyn->>Task: post_dynamics 与 reward 与 termination_prob
    Dyn-->>Alg: 奖励 终止概率 集成不确定性
    Alg->>Alg: 奖励加 uncertainty_penalty_weight 乘不确定性
  end
  Alg->>Alg: PPO 更新 联合真实与想象 rollout 存储
```

离线分支：`scripts/train_offline.py` 用 `DatasetEnv` 读取 `state_action_data_0.csv` 并按段回放，`step` 忽略动作，不接仿真；`AnymalDFlatOfflineRunnerCfg` 经 `create_rsl_rl_runner` 构建 runner 后调用 `runner.learn`，想象 rollout 起点来自数据集状态。可视化入口是 `...-Visualize` 任务：`ManagerBasedVisualizeEnv` 成对放置仿真机器人与由 `VisualizeRunner` 注入的 `dynamics` 自回归预测机器人。

图依据：`leggedrobotics/robotic_world_model@1a603a1` 与其依赖的 `leggedrobotics/rsl_rl_rwm@56a06d5`（2026-12-07 核对），通读了 README、`scripts/train_offline.py`、`envs/dataset_env.py`、`envs/visualize_env.py`、`rsl_rl/rwm_cfg.py`、ANYmal D 任务注册与 `rsl_rl_rwm_cfg.py`，以及 `rsl_rl_rwm` 的 `on_policy_runner.py` 学习循环、`mbpo_ppo.py` 与 `recurrent_dynamics.py`；未安装 Isaac Lab、未下载 LFS 权重与数据、未运行训练，`isaaclab train` 命令内部实现未展开。注意：该仓 README 于 2026-12-07 已发布 v2.0（Isaac Lab 3.1、RSL-RL 6，含 Unitree G1，旧版保留在 `legacy` 分支），与本页前文基于 v1 的表述有差异；Lite 仓未纳入本图。

## 常见误区或局限

- **「世界模型」≠ 文生视频：** 本线的预测对象是 **机器人状态与特权量**，不要与 [生成式世界模型](../methods/generative-world-models.md) 的像素 rollout 混为同一评测口径。
- **Lite README 的 `play.py` 示例** 指向 **Isaac Lab 生态**，Lite 仓本身 **不自带** 该脚本路径；部署需回到完整扩展或自行接入策略运行时。
- **版本锁：** 完整扩展 README 钉死 **Isaac Lab / Sim** 与 **Python 3.10**；升级主版本前需核对扩展与 **rsl_rl_rwm** 兼容性。

## 关联页面

- [Model-Based RL（基于模型的强化学习）](../methods/model-based-rl.md) — MBPO/MOPO、Dyna 与想象 rollout 文献坐标
- [Generative World Models（生成式世界模型）](../methods/generative-world-models.md) — 与本路线术语对照：像素生成 vs 状态动力学
- [Isaac Gym / Isaac Lab](./isaac-gym-isaac-lab.md) — 完整扩展的安装与任务注册语境
- [ANYmal 四足机器人](./anymal.md) — 参考平台与 RSL 研究脉络
- [Latent Imagination（潜空间想象）](../concepts/latent-imagination.md) — 其他「在模型中 rollout」范式对照
- [Online MBRL via Online Optimization](./paper-online-mbrl-robot-control.md) — 同属 ETH 脉络的「真机轨迹一阶更新」对照（液压/软臂；不靠想象 PPO）

## 参考来源

- [robotic_world_model（Isaac Lab 扩展）归档](../../sources/repos/leggedrobotics_robotic_world_model.md)
- [robotic_world_model_lite 归档](../../sources/repos/leggedrobotics_robotic_world_model_lite.md)
- Li et al., *Robotic World Model: A Neural Network Simulator for Robust Policy Optimization in Robotics*, [arXiv:2501.10100](https://arxiv.org/abs/2501.10100)
- Li et al., *Uncertainty-Aware Robotic World Model Makes Offline Model-Based Reinforcement Learning Work on Real Robots*, [arXiv:2504.16680](https://arxiv.org/abs/2504.16680)
- [Online MBRL 论文归档（RSL 真机在线对照）](../../sources/papers/online_mbrl_robot_control_arxiv_2510_18518.md)

## 推荐继续阅读

- [leggedrobotics/rsl_rl_rwm（GitHub）](https://github.com/leggedrobotics/rsl_rl_rwm) — README 要求的 model-based RSL-RL 分支
- [Isaac Lab 安装文档](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html)
- Janner et al., *When to Trust Your Model: Model-Based Policy Optimization (MBPO)*, [arXiv:1906.08249](https://arxiv.org/abs/1906.08249) — 在线短模型 rollout 经典参照
