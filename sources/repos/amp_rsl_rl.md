# AMP-RSL-RL

> 来源归档

- **标题：** AMP-RSL-RL
- **类型：** repo
- **链接：** https://github.com/gbionics/amp-rsl-rl
- **PyPI：** `pip install amp-rsl-rl`（注：README 正文第 9 行曾误拼为 `amp-rl-rsl`，实际 `pyproject.toml` 包名与安装命令均为 `amp-rsl-rl`）
- **维护者：** Istituto Italiano di Tecnologia (IIT) / Generative Bionics S.r.l.（Giulio Romualdi、Giuseppe L'Erario）
- **上游论文：** AMP (Peng et al., 2021)；对称性增广遵循 Mittal et al. (ICRA 2024, `10.1109/ICRA57147.2024.10611493`)
- **License：** BSD-3-Clause
- **上游状态：** 截至 `2026-12-06` 活跃维护，最新提交 `2331823`（`2026-11-18`，`pushed_at: 2026-11-24`）。2026-11 已迁移至 `rsl-rl-lib >= 5.5.1, < 6` 与 Isaac Lab v3.0.0（提交 `bf5e122`、`f37ced0`、`2331823`），不再支持旧版 `rsl-rl` 的 `ActorCritic` / `policy` 配置。
- **入库日期：** 2026-06-08
- **核对日期：** 2026-12-06
- **核对范围：** 2026-12-06 克隆 `gbionics/amp-rsl-rl@2331823` 通读 `README.md`、`pyproject.toml`、`amp_rsl_rl/runners/amp_on_policy_runner.py`、`amp_rsl_rl/algorithms/amp_ppo.py`、`amp_rsl_rl/networks/ac_moe.py`，核对 `rsl-rl 5` 配置布局、Isaac Lab 3 `xyzw` 四元数约定、`MoEModel`、多帧 AMP 窗口与 `pixi` 测试配置；未实际运行 GPU 训练或 Isaac Lab 仿真。
- **通读：** 已完成
- **一句话说明：** 在 `rsl-rl-lib >= 5.5.1` 的 PPO 上扩展 AMP（对抗式运动先验），支持 `MLPModel`/`MoEModel` 与对称性数据增广，面向 Isaac Lab 3 让人形等机器人从 `.npy` 动捕数据学习运动技能。
- **沉淀到 wiki：** 是 → [`wiki/entities/amp-rsl-rl.md`](../../wiki/entities/amp-rsl-rl.md)

## 生态位置

- 框架：构建于 [rsl_rl](https://github.com/leggedrobotics/rsl_rl)（`rsl-rl-lib >= 5.5.1, < 6`），要求 Python >= 3.12、`torch >= 2.7.0`、`tensordict >= 0.7.0`。
- 关键更新（2026-11 `@2331823`）：采用 `actor` / `critic` 独立配置与 TensorDict 观测组（`actor` / `critic` / `amp`），四元数统一为 `xyzw`（SciPy / Isaac Lab 3 约定）；`AMP_PPO` 支持 `use_mixed_precision`（PPO 用 bfloat16 autocast，判别器保持 fp32）、`share_cnn_encoders`、`torch_compile_mode`、`check_for_nan` 与每次迭代末统一更新观测归一化；支持多帧判别器窗口（`num_frames >= 2`、`frame_stride >= 1`）及 `VelocityRepresentation`（`body_fixed` / `mixed`）；不支持多卡训练与 RND。
- 与 [AMP_for_hardware](amp_for_hardware.md)、[amp_mjlab](amp_mjlab.md) 同属「重定向/动捕产物 → AMP 风格策略」的消费侧；本仓偏人形、可 `pip install amp-rsl-rl` 直接接入现代 Isaac Lab 3 + `rsl-rl 5` 栈，配套数据集为 Hugging Face `ami-iit/amp-dataset`。
