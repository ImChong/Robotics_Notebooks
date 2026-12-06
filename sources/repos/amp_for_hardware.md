# AMP_for_hardware

> 来源归档

- **标题：** AMP_for_hardware
- **类型：** repo
- **链接：** https://github.com/escontra/AMP_for_hardware（维护者 Alejandro Escontrela / `escontra`；旧引用 `Alescontrela/AMP_for_hardware` 已 404）
- **论文项目页：** https://bit.ly/3hpvbD6
- **上游论文：** AMP (Peng et al., 2021)
- **License：** BSD-3-Clause（`LICENSE`，ETH Zurich / NVIDIA）
- **上游状态：** 截至 `2026-12-06` 未归档（`archived: false`），`main` 最新提交 `bfb0dbd`（`2022-04-27`，`Add example checkpoint for AP policy.`），无新代码演进。
- **入库日期：** 2026-06-08
- **核对日期：** 2026-12-06
- **核对范围：** 2026-12-06 克隆 `escontra/AMP_for_hardware@bfb0dbd` 通读 `README.md`、`LICENSE`、`setup.py`、`legged_gym/envs/__init__.py`、`legged_gym/envs/a1/a1_amp_config.py`，并核对既有源码时序涉及的 `train.py` / `play.py` / `legged_robot.py` / `amp_on_policy_runner.py` / `amp_ppo.py` / `amp_discriminator.py` / `motion_loader.py` 入口与任务注册；未运行 Isaac Gym 或真机。
- **通读：** 已完成
- **一句话说明：** 将 Adversarial Motion Priors 落到真实四足硬件的早期工程实现，基于 Isaac Gym + legged_gym；提供参考运动处理与风格判别器训练范式。
- **沉淀到 wiki：** 是 → [`wiki/entities/amp-for-hardware.md`](../../wiki/entities/amp-for-hardware.md)

## 生态位置

- 依赖 [legged_gym](legged_gym.md)、[rsl_rl](https://github.com/leggedrobotics/rsl_rl)。
- 仓库 `legged_gym/envs/__init__.py` 仅注册 `a1` 与 `a1_amp` 两项任务（`A1AMPCfg`：`num_envs=5480`、`num_observations=42`、`num_privileged_obs=48`、RSI 概率 `0.85`、`stiffness=80`、`damping=1.0`、`action_scale=0.25`、`decimation=6`），参考动捕存于 `datasets/mocap_motions/` 与 `datasets/hopturn/`。
- 被 [MetalHead](metalhead.md) 等四足 AMP 项目 fork/引用。
