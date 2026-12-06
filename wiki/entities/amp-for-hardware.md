---
type: entity
tags: [repo, quadruped, amp, legged-gym, isaac-gym, nvidia]
status: complete
updated: 2026-12-06
summary: "escontra/AMP_for_hardware 将 Adversarial Motion Priors 落到 Isaac Gym 四足硬件训练栈，是 MetalHead 等项目的上游基线。"
original: ../../sources/repos/amp_for_hardware.md
related:
  - ../methods/amp-reward.md
  - ./legged-gym.md
  - ./metalhead.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/repos/amp_for_hardware.md
---

# AMP_for_hardware

## 一句话定义

**AMP_for_hardware**（<https://github.com/escontra/AMP_for_hardware>）由 Alejandro Escontrela（UC Berkeley，GitHub：`escontra`）维护，是将 **AMP（对抗式运动先验）** 从角色动画工程化落到 **Unitree A1 四足机器人 + Isaac Gym** 的早期开源实现（BSD-3-Clause），建立在 [legged_gym](./legged-gym.md) 与 [rsl_rl](https://github.com/leggedrobotics/rsl_rl) 之上。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AMP | Adversarial Motion Prior | 判别器约束策略状态转移分布接近参考运动 |
| RL | Reinforcement Learning | 基于 PPO 的四足运动策略训练 |
| MoCap | Motion Capture | 风格参考动作库（仅需约 4.5 秒片段） |
| Sim2Real | Simulation to Real | 加域随机化与 PD 执行器参数后迁移至 A1 真机 |

## 为什么重要

- **参考运动 → 风格策略的四足奠基栈**：给出了如何将动捕参考轨迹整理为 AMP 判别器状态转移输入并与任务奖励融合的完整开源范式，是四足「重定向/动捕产物如何消费」的标准基线之一。
- **轻量化参考数据需求**：原项目 README 指出仅用约 4.5 秒参考动捕片段即可约束四足步态风格，无需手工堆砌复杂步态奖励项。
- **下游衍生基础**：[MetalHead](./metalhead.md) 等项目直接基于本仓扩展跳跃与跌倒恢复等高动态技能。

## 核心机制

- **环境与任务配置（`legged_gym/envs/__init__.py`、`a1_amp_config.py`）**：仅注册 `a1` 与 `a1_amp` 两项任务。`A1AMPCfg` 默认启用 `num_envs=5480`、`num_observations=42`、`num_privileged_obs=48`，并以 `reference_state_initialization=True`（概率 `0.85`）从 `datasets/mocap_motions/*` 采样初始状态。
- **判别器与联合更新（`amp_discriminator.py`、`amp_ppo.py`）**：`AMPDiscriminator` 对策略与专家转移 `(amp_obs, next_amp_obs)` 打分并计算风格奖励与任务奖励的线性混合；`AMPPPO` 在同一迭代中结合 PPO 代理目标、判别器 MSE 损失与梯度惩罚（`compute_grad_pen`）联合更新。
- **PD 执行与域随机化**：控制采用 `control_type='P'`（`stiffness=80.0`、`damping=1.0`、`action_scale=0.25`、`decimation=6`），并在训练中随机化摩擦系数（`[0.25, 1.75]`）、基座附加质量（`[-1, 1] kg`）、外推扰动及 PD 增益倍乘。

## 源码运行时序图

入口：`python legged_gym/scripts/train.py --task=a1_amp`（训练）；`python legged_gym/scripts/play.py --task=a1_amp`（回放）。

```mermaid
sequenceDiagram
  participant T as legged_gym/scripts/train.py
  participant TR as legged_gym/utils/task_registry.py
  participant ENV as legged_gym/envs/base/legged_robot.py LeggedRobot
  participant RN as rsl_rl/runners/amp_on_policy_runner.py AMPOnPolicyRunner
  participant ML as rsl_rl/datasets/motion_loader.py AMPLoader
  participant AL as rsl_rl/algorithms/amp_ppo.py AMPPPO
  participant DS as rsl_rl/algorithms/amp_discriminator.py AMPDiscriminator
  participant IG as Isaac Gym 仿真

  T->>TR: make_env(name='a1_amp', args)（envs/__init__.py 已注册）
  TR->>ENV: 构造 LeggedRobot 环境（配置来自 a1_amp_config.py）
  T->>TR: make_alg_runner(env, name, args)
  TR->>RN: eval(runner_class_name)(env, train_cfg, log_dir, device)
  RN->>ML: AMPLoader 读取 datasets/ 中的参考动作
  RN->>DS: 创建判别器
  RN->>AL: alg_class(actor_critic, discriminator, amp_data, amp_normalizer, ...)
  T->>RN: learn(max_iterations, init_at_random_ep_len=True)

  loop 每次迭代，采集 num_steps_per_env 步
    RN->>AL: act(obs, critic_obs, amp_obs)
    RN->>ENV: step(actions)
    ENV->>ENV: clip actions，render()
    loop control.decimation 次
      ENV->>IG: _compute_torques → set_dof_actuation_force_tensor → simulate
    end
    ENV->>ENV: post_physics_step → compute_reward / compute_observations
    ENV-->>RN: obs, rewards, dones, reset_env_ids, terminal_amp_states
    RN->>ENV: get_amp_observations()
    RN->>DS: predict_amp_reward(amp_obs, next_amp_obs, rewards)（任务奖励与判别器奖励融合）
    RN->>AL: process_env_step(rewards, dones, infos, next_amp_obs)
  end

  RN->>AL: compute_returns(critic_obs)
  RN->>AL: update()
  AL->>ML: feed_forward_generator（专家动作样本）
  AL->>DS: 判别器对策略样本与专家样本打分，MSE 损失 + compute_grad_pen
  AL->>AL: loss.backward()，optimizer.step()（策略 PPO 与判别器联合更新）
  RN->>RN: save model_<iter>.pt
```

图依据：`escontra/AMP_for_hardware@bfb0dbd`（2026-12-06 核对上游仍停留在同一提交且未归档），读过 `README.md`、`LICENSE`、`setup.py`、`legged_gym/envs/__init__.py`、`legged_gym/envs/a1/a1_amp_config.py` 及上述时序涉及的脚本与 `rsl_rl` 核心模块；未运行仿真或真机。

## 工程实践

- **运行环境要求**：须按 README 安装 Python 3.8（支持 3.6–3.8）、PyTorch 1.10（CUDA 11.3）及 **Isaac Gym Preview 3**（明确不兼容 Preview 2），并依次在 `AMP_for_hardware/rsl_rl` 与根目录执行 `pip install -e .`。
- **常用参数与调试**：无头训练加 `--headless`；CPU/GPU 混合调试可通过 `--sim_device=cpu`、`--rl_device=cpu` 切换；渲染界面按 `v` 可暂停画面提升采样吞吐，模型保存在 `logs/<experiment_name>/<date_time>_<run_name>/model_<iteration>.pt`。
- **参考数据与链接校验**：仓内 `datasets/mocap_motions/` 与 `datasets/hopturn/` 存放参考动作；历史文档中的 `Alescontrela/AMP_for_hardware` 地址已 404，现行有效仓库为 `escontra/AMP_for_hardware`。

## 局限与风险

- **上游栈老旧且停止演进**：代码最后提交为 `2022-04-27`（`@bfb0dbd`），绑定旧版 Isaac Gym Preview 3、Python 3.8 与旧版 `rsl_rl`，未迁移至 Isaac Lab 或现代 `rsl-rl-lib`；新项目通常优先考虑 [AMP-RSL-RL](./amp-rsl-rl.md) 或 [amp_mjlab](./amp-mjlab.md)。
- **机型范围有限**：仓内注册环境仅覆盖 Unitree A1（`a1`、`a1_amp`），迁移至其他四足或人形需自行适配 URDF、关节顺序与观测维度。
- **验证边界**：本文结论基于上游源码与配置静态通读，未在本地实际启动 Isaac Gym 仿真或实机部署验证。

## 关联页面

- [AMP 奖励设计](../methods/amp-reward.md)
- [legged_gym](./legged-gym.md)
- [MetalHead](./metalhead.md)
- [Locomotion](../tasks/locomotion.md)

## 参考来源

- [AMP_for_hardware 仓库归档](../../sources/repos/amp_for_hardware.md)（含 2026-12-06 上游状态与一手源码通读核对：`escontra/AMP_for_hardware@bfb0dbd`）

## 推荐继续阅读

- GitHub（作者维护仓）：<https://github.com/escontra/AMP_for_hardware>
- 项目主页：<https://bit.ly/3hpvbD6>
- [AMP 方法页](../methods/amp-reward.md)
