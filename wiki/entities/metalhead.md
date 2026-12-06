---
type: entity
tags: [repo, quadruped, amp, unitree-a1, legged-gym]
status: complete
updated: 2026-12-06
summary: "inspirai/MetalHead 在 Unitree A1 上用 AMP 实现自然行走、跳跃与跌倒恢复，基于 AMP_for_hardware + Isaac Gym + legged_gym。"
original: ../../sources/repos/metalhead.md
related:
  - ./amp-for-hardware.md
  - ./legged-gym.md
  - ../methods/amp-reward.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/repos/metalhead.md
---

# MetalHead

## 一句话定义

**MetalHead**（<https://github.com/inspirai/MetalHead>）是 INSPIR.AI 开源的 Unitree A1 四足高动态控制仓库（BSD-3-Clause），基于 [AMP_for_hardware](./amp-for-hardware.md) 与 [legged_gym](./legged-gym.md) 在 **Isaac Gym** 中实现自然行走、跑动、指令跳跃与摔倒恢复。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AMP | Adversarial Motion Prior | 从参考运动库学习风格约束 |
| A1 | Unitree A1 Quadruped | 宇树四足科研平台 |
| RL | Reinforcement Learning | PPO + 风格判别器联合训练 |
| PD | Proportional-Derivative Control | 位置 PD 目标驱动（`set_dof_position_target_tensor`） |
| Sim2Real | Simulation to Real | 论文/项目强调 PD 与梯度惩罚对真机迁移的影响 |

## 为什么重要

- **四足 AMP 高动态工程样板**：展示如何将 [AMP_for_hardware](./amp-for-hardware.md) 从常规平地步态扩展到跳跃（`a1_amp_jump`、`a1_amp_jump_cmd`）与摔倒自恢复，并量化关键超参对高动态动作收敛的影响。
- **判别器梯度惩罚与任务插值权衡**：明确指出高动态动捕（跳跃）需降低判别器梯度惩罚（`disc_grad_penalty = 0.01`）并平衡任务与风格权重（`amp_task_reward_lerp = 0.3`）。

## 核心机制

- **扩展观测与剥离式 AMP 输入（`README.md`、`a1_amp_jump_cmd_config.py`）**：策略观测扩展至 51 维，新增基座高度 `root_h`、基座横滚/俯仰角 `root_euler[:, :2]`、四足端相对坐标 `flat_local_key_pos` 与跳跃触发信号 `jump_sig`；`amp_policy_obs` 则从策略观测中去掉 `commands` 与 `jump_sig`，避免判别器受指令信号干扰。
- **位置 PD 控制与摔倒恢复初始化**：动作改为位置 PD 控制（`set_dof_position_target_tensor`，物理仿真 200 Hz / `decimation=6` 即策略约 33.3 Hz，`all_stiffness=80.0`、`all_damping=1.0`、`action_scale=0.75`）；引入 `recovery_init_prob = 0.15` 与 `_reset_root_states_rec` 在三轴欧拉角随机采样摔倒初态，配合 `_reward_jump_up` 训练跳跃起跳。
- **动捕加权与任务注册（`envs/__init__.py`）**：注册 `a1`、`a1_amp_locomotion`、`a1_amp_jump`、`a1_amp_jump_cmd` 与 `a1_amp_jump_cmd_play`（`LeggedRobotV2`）；`datasets/mocap_motions_jump_cmd/` 中跳跃片段权重设为 `1.5`，`gallop`/`trot`/`turn` 设为 `0.5`。

## 源码运行时序图

入口：按 `AMP_for_hardware` 配置好 Isaac Gym 后，运行 `python legged_gym/scripts/train.py --task=a1_amp_jump_cmd --headless True`（推理演示为 `legged_gym/scripts/play.py`）。

```mermaid
sequenceDiagram
    participant U as train.py train()
    participant TR as task_registry make_env 与 make_alg_runner
    participant LR as LeggedRobot 环境 legged_robot.py
    participant R as AMPOnPolicyRunner
    participant P as AMP_PPO amp_ppo.py
    participant D as AMPDiscriminator
    participant L as AMPLoader 专家运动数据
    U->>TR: make_env(name a1_amp_jump_cmd, args)
    TR->>LR: 按 A1AMPJumpCMDCfg 构造环境
    U->>TR: make_alg_runner(env, name, args)
    TR->>R: eval runner_class_name 即 AMPOnPolicyRunner
    R->>L: 载入 amp_motion_files
    R->>D: 构造判别器
    R->>P: 构造 AMP_PPO(actor_critic, discriminator, amp_data, normalizer)
    U->>R: learn(max_iterations, init_at_random_ep_len)
    loop 每次迭代的每个 rollout 步
        R->>P: act(obs, critic_obs, amp_obs)
        R->>LR: env.step(actions)
        LR->>LR: simulate 后 fetch_results，进入 post_physics_step
        LR->>LR: check_termination、compute_reward、get_amp_observations、reset_idx、compute_observations
        LR-->>R: obs、rewards、dones、infos、reset_env_ids、terminal_amp_states
        R->>LR: get_amp_observations 取 next_amp_obs
        R->>D: predict_amp_reward(amp_obs, next_amp_obs, rewards, normalizer)
        D-->>R: 返回用于 PPO 的组合奖励
        R->>P: process_env_step(rewards, dones, infos, next_amp_obs)
    end
    R->>P: compute_returns(critic_obs)
    R->>P: update()
    P->>L: feed_forward_generator 取专家样本
    P->>D: 判别器前向，MSE 对抗损失与梯度惩罚
    P->>P: PPO surrogate 与 value 损失，Adam 更新策略与判别器
    R->>R: log，save model_迭代数.pt
```

图依据：`inspirai/MetalHead@1f55679`（2026-12-06 核对上游仍停留在同一提交），读过 `README.md`、`LICENSE`、`legged_gym/envs/__init__.py`、`legged_gym/envs/a1/a1_amp_jump_cmd_config.py` 及上述时序涉及的 `legged_gym` 与 `rsl_rl` 模块；未运行仿真或真机。

## 工程实践

- **配置敏感超参**：README 强调 `action_scale=0.75`（`a1_amp_jump_cmd_config.py` 中仍带 `# TODO` 注释）、`all_stiffness=80.0` / `all_damping=1.0`、`resampling_time=2.`、`episode_length_s=10.` 对指令跳跃与恢复表现高度敏感。
- **恢复模式终止条件**：`A1AMPJumpCMDCfg` 将 `penalize_contacts_on` 与 `terminate_after_contacts_on` 均置为空列表 `[]`，允许躯干触地后继续自恢复，而常规行走配置仍开启触地终止。
- **回放视角追踪**：`play.py` 在 `MOVE_CAMERA` 模式下以固定相对位姿与偏航角跟随机器人根部，便于观察跳跃与恢复轨迹。

## 局限与风险

- **上游栈停更且依赖旧版 Isaac Gym**：最后提交为 `2023-05-12`（`@1f55679`），绑定旧版 Isaac Gym Preview 3、Python 3.8 与早期 `rsl_rl`，未提供 Isaac Lab 或 MuJoCo 实现。
- **高动态安全与实机迁移风险**：跳跃配置关闭了触地终止（`terminate_after_contacts_on=[]`）并将 `action_scale` 放大至 `0.75`，若直接迁移真机 A1 需额外校验关节力矩上限（`all_effort`）与落地冲击保护；部分扩展说明放在外部 GitHub Wiki 与演示 PPT。
- **验证边界**：本文基于仓库静态源码与 README 核对整理，未运行 Isaac Gym 训练、回放或 Unitree A1 真机测试。

## 关联页面

- [AMP_for_hardware](./amp-for-hardware.md)
- [legged_gym](./legged-gym.md)
- [AMP 奖励设计](../methods/amp-reward.md)
- [Locomotion](../tasks/locomotion.md)

## 参考来源

- [MetalHead 仓库归档](../../sources/repos/metalhead.md)（含 2026-12-06 上游状态与一手源码通读核对：`inspirai/MetalHead@1f55679`）

## 推荐继续阅读

- GitHub：<https://github.com/inspirai/MetalHead>
- MetalHead GitHub Wiki：<https://github.com/inspirai/MetalHead/wiki>
