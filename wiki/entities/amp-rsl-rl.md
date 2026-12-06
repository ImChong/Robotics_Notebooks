---
type: entity
tags: [repo, humanoid, amp, rsl-rl, imitation-learning, eth]
status: complete
updated: 2026-12-06
summary: "gbionics/amp-rsl-rl 在 rsl-rl-lib (>=5.5.1) 的 PPO 上扩展 AMP（对抗式运动先验），支持 Isaac Lab 3、MoEModel 与对称性增广，面向人形从 .npy 动捕学习运动技能。"
original: ../../sources/repos/amp_rsl_rl.md
related:
  - ../methods/amp-reward.md
  - ./amp-for-hardware.md
  - ./amp-mjlab.md
  - ../methods/imitation-learning.md
  - ./rsl-rl.md
sources:
  - ../../sources/repos/amp_rsl_rl.md
---

# AMP-RSL-RL

## 一句话定义

**AMP-RSL-RL**（<https://github.com/gbionics/amp-rsl-rl>）由 **Istituto Italiano di Tecnologia (IIT)** 与 **Generative Bionics S.r.l.**（Giulio Romualdi、Giuseppe L'Erario）维护，是在现代 [RSL-RL](./rsl-rl.md)（`rsl-rl-lib >= 5.5.1, < 6`）PPO 之上扩展 **AMP（对抗式运动先验）** 的轻量 PyPI 库（`pip install amp-rsl-rl`，BSD-3-Clause），支持 **Isaac Lab 3**、**MoE 策略网络** 与 **对称性增广**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AMP | Adversarial Motion Prior | 判别器约束策略状态转移分布接近参考运动 |
| PPO | Proximal Policy Optimization | 基于 `rsl-rl-lib >= 5.5.1` 的基础策略优化算法 |
| RSL-RL | Robotic Systems Lab RL | ETH RSL 维护的 GPU RL 训练库 |
| MoE | Mixture of Experts | `amp_rsl_rl.networks.MoEModel` 多专家门控策略选项 |
| MoCap | Motion Capture | `.npy` 格式参考动作数据来源 |

## 为什么重要

- **现代 Isaac Lab 3 + `rsl-rl 5` 栈的 AMP 消费端**：与停留在旧版 Isaac Gym 的 [AMP_for_hardware](./amp-for-hardware.md) 不同，本仓于 2026-11 已完成对 **Isaac Lab v3.0.0** 与 **`rsl-rl-lib >= 5.5.1`** 的全面迁移（`@bf5e122`、`@f37ced0`、`@2331823`），保持与上游 PPO 一致的 `TensorDict` 观测组、`bfloat16` 混合精度及观测归一化同步语义。
- **对称性增广与镜像损失**：按 Mittal 等（ICRA 2024）同时对 PPO 输入、AMP 判别器及专家/策略经验池应用 `symmetry_cfg` 数据增广与镜像正则化，提升步态对称性与样本效率。
- **多帧窗口与专家混合架构**：支持多帧判别器时间窗（`num_frames >= 2`、`frame_stride >= 1`）与可插拔 `MoEModel`（`ActorMoE` 多专家加权输出），并可通过 `pip` 与 `pixi` 复现测试。

## 核心机制

- **`rsl-rl 5` 配置与 `xyzw` 约定（`amp_on_policy_runner.py`）**：`AMPOnPolicyRunner` 解析独立的 `actor` / `critic` 模型配置（支持 `MLPModel`、`RNNModel`、`CNNModel` 或 `amp_rsl_rl.networks:MoEModel`）与 `actor` / `critic` / `amp` 观测组；`AMPLoader` 读取含 `joints_list`、`joint_positions`、`root_position`、`root_quaternion`（**`xyzw`**，Isaac Lab 3 约定）与 `fps` 的 `.npy` 字典，执行 SLERP 插值、有限差分速度估计与 `VelocityRepresentation`（`body_fixed` / `mixed`）转换。
- **在线风格奖励与滑动历史窗**：rollout 期间维护长度为 `(num_frames - 1) * frame_stride` 的 `amp_history` 滑窗（跨回合重置时以当前帧填充防泄漏），经 `Discriminator.predict_reward` 计算风格奖励，按 `rewards = (1 - style_weight) * task_reward + style_weight * style_reward` 融合。
- **与上游 `rsl-rl` 对齐的更新循环（`amp_ppo.py`）**：rollout 期间冻结观测归一化器以保证旧对数概率一致；`update()` 内在 `bfloat16` autocast 下计算 PPO 损失（支持 `use_smooth_ratio_clipping` 与 `mirror_loss`），判别器保持 `fp32` 联合反传与梯度惩罚（`lambda_=10`），每次迭代末再统一用整段 rollout 刷新 `actor` / `critic` 归一化统计。

## 源码运行时序图

入口：库无 CLI 入口，由用户训练脚本构造 `AMPOnPolicyRunner(env, train_cfg, log_dir, device)` 并调用 `learn(num_learning_iterations)`（数据读取示例见 `example/load_amp_dataset.py`）。

```mermaid
sequenceDiagram
  participant U as 用户训练脚本
  participant RN as amp_on_policy_runner.py AMPOnPolicyRunner
  participant ML as utils/motion_loader.py AMPLoader
  participant DS as networks/discriminator.py Discriminator
  participant AL as algorithms/amp_ppo.py AMP_PPO
  participant ENV as 外部 VecEnv（提供 obs["amp"]）
  participant ST as storage/replay_buffer.py

  U->>RN: AMPOnPolicyRunner(env, train_cfg, log_dir, device)
  RN->>RN: resolve_class 解析 actor/critic 模型（MLPModel 或 MoEModel）
  RN->>ML: AMPLoader(..., velocity_representation, num_frames, frame_stride)
  RN->>DS: Discriminator(input_dim=num_amp_obs*num_frames, ...)
  RN->>AL: AMP_PPO(discriminator, amp_data, actor, critic, ...) + compile()
  RN->>AL: init_storage(...) 初始化 TensorDict RolloutStorage
  U->>RN: learn(num_learning_iterations)

  loop 每次迭代的 num_steps_per_env rollout
    RN->>AL: act(obs)（stochastic_output=True，冻结归一化）
    RN->>AL: act_amp(amp_obs)（采样 amp_history 滑窗前帧）
    RN->>ENV: step(actions)
    ENV-->>RN: obs（含 "amp"）, rewards, dones, extras
    RN->>DS: predict_reward(amp_obs, next_amp_obs)
    RN->>RN: rewards = (1 - style_weight) * 任务奖励 + style_weight * 风格奖励
    RN->>AL: process_env_step(obs, rewards, dones, extras)
    RN->>AL: process_amp_step(next_amp_obs)
  end

  RN->>AL: compute_returns(obs)
  RN->>AL: update()
  AL->>ST: 采样策略侧与专家侧 AMP 批次
  opt symmetry_cfg 启用
    AL->>AL: _apply_symmetry / discriminator.apply_symmetry
  end
  AL->>DS: 判别器前向（fp32）+ compute_loss 与梯度惩罚
  AL->>AL: PPO 损失（可选 bfloat16 autocast）+ 联合优化器 step()
  AL->>AL: 迭代末统一 update_normalization(obs)
  RN->>RN: save(model_<it>.pt) 并 export_policy_as_onnx
```

图依据：`gbionics/amp-rsl-rl@2331823`（2026-12-06 核对），通读 `README.md`、`pyproject.toml`、`amp_rsl_rl/runners/amp_on_policy_runner.py`、`amp_rsl_rl/algorithms/amp_ppo.py` 与 `amp_rsl_rl/networks/ac_moe.py`；未运行训练或仿真。

## 工程实践

- **版本与依赖门槛**：`pyproject.toml` 要求 **Python >= 3.12**、`torch >= 2.7.0`、`tensordict >= 0.7.0`、`rsl-rl-lib >= 5.5.1, < 6`；可通过 `pip install amp-rsl-rl` 安装，开发验证可用 `pixi run test` 或 `pixi run -e rsl-rl-min test`（锁定 `rsl-rl-lib == 5.5.1`）。
- **配置迁移要点**：旧版 `rsl-rl` 的 `ActorCritic` 与 `policy` 配置键已废弃，必须改用 `actor` / `critic` 独立字典及 `obs_groups`；`.npy` 动捕的 `root_quaternion` 须采用 **`xyzw`** 顺序，与 Isaac Lab 3 对齐。
- **生态分工**：与 [amp_mjlab](./amp-mjlab.md)（mjlab 栈）、[AMP_for_hardware](./amp-for-hardware.md)（旧版 Isaac Gym 四足）互补；可直接接入 Hugging Face `ami-iit/amp-dataset` 与 TensorBoard / WandB / MLflow / Neptune。

## 局限与风险

- **特性不支持项**：README 与 `AMPOnPolicyRunner` 源码明确不支持**多 GPU 分布式训练**（`multi_gpu_cfg` 会被剔除）与 **RND 内在好奇心**（`rnd_cfg` 会被剔除）。
- **版本锁定与文档勘误**：强依赖 Python 3.12+ 与 `rsl-rl-lib >= 5.5.1`，不向后兼容旧版 `legged_gym` 栈；另 README 正文第 9 行曾将 PyPI 包名误拼为 `amp-rl-rsl`，实际命令与 `pyproject.toml` 均为 `amp-rsl-rl`。
- **验证边界**：本次仅完成源码与测试配置静态核对，未启动 Isaac Lab 3 仿真训练或真机验证。

## 关联页面

- [AMP 奖励设计](../methods/amp-reward.md)
- [AMP_for_hardware](./amp-for-hardware.md)
- [amp_mjlab](./amp-mjlab.md)
- [Imitation Learning](../methods/imitation-learning.md)
- [RSL-RL](./rsl-rl.md) — 官方 PPO / 蒸馏后端；本仓是 AMP 扩展

## 参考来源

- [AMP-RSL-RL 仓库归档](../../sources/repos/amp_rsl_rl.md)（含 2026-12-06 上游更新核对：`gbionics/amp-rsl-rl@2331823`）

## 推荐继续阅读

- GitHub：<https://github.com/gbionics/amp-rsl-rl>
- [AMP 方法页](../methods/amp-reward.md)
- [Hugging Face：ami-iit/amp-dataset](https://huggingface.co/datasets/ami-iit/amp-dataset)
