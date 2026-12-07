# robotic_world_model_lite（无仿真依赖的 RWM / RWM-U 轻量管线）

> 来源归档

- **标题：** Robotic World Model Lite
- **类型：** repo（纯 Python / PyTorch；**无 Isaac Sim 依赖**）
- **组织：** ETH Zurich — RSL / LAS 等（与完整扩展同一作者群，见 README）
- **代码：** <https://github.com/leggedrobotics/robotic_world_model_lite>
- **快速体验：** [Google Colab 笔记本](https://colab.research.google.com/drive/1SRL0ss59RxMp-MwY38Pi6iRW-VTFeku6?usp=sharing)（README 链接）
- **完整扩展对照：** [robotic_world_model](https://github.com/leggedrobotics/robotic_world_model)（Isaac Lab 在线采集 + 预训练 + 评测全链路）
- **论文 / 项目页：** 与完整版相同 — RWM [arXiv:2501.10100](https://arxiv.org/abs/2501.10100)；RWM-U [arXiv:2504.16680](https://arxiv.org/abs/2504.16680)
- **入库日期：** 2026-05-17
- **最后更新：** 2026-12-07
- **核对范围：** 2026-12-07 通读 `leggedrobotics/robotic_world_model_lite` 仓库 `readme.md` 及核心源码（`scripts/train.py`、`scripts/policy_training.py`、`scripts/model_training.py`、`scripts/envs/base.py`、`scripts/envs/anymal_d_flat.py`、`scripts/configs/anymal_d_flat_cfg.py`）；未在本地运行 Conda/GPU 训练或打开外部 Colab 笔记本。
- **通读：** 已完成
- **一句话说明：** 仅保留 **离线想象** 路径：用 **集成 RNN 动力学**（仓库内 `pretrain_rnn_ens.pt`）在 **CSV 初始状态** 上 rollout 虚构环境，训练 **模型基策略**；支持 **Weights & Biases** 日志；适合无法安装 Isaac Lab 时对齐论文 **MOPO-PPO / RWM-U** 行为，策略部署与 `play` 仍需回到 **Isaac Lab 扩展或官方任务注册表**（README 所述）。
- **沉淀到 wiki：** [Robotic World Model（ETH RSL，RWM / RWM-U）](../../wiki/entities/robotic-world-model-eth-rsl.md)

---

## README 与核心源码归纳（安装、入口、实现细节）

1. **定位与环境：** 面向不安装 Isaac Lab 仿真器的用户（Conda `python=3.10`，`pip install -e .` 安装 `rwm_lite`；主说明文件为小写 `readme.md`，另附 Colab 快速入口）。
2. **训练入口与默认行为（`scripts/train.py` + `scripts/configs/anymal_d_flat_cfg.py`）：** `wandb login` 后执行 `python scripts/train.py --task anymal_d_flat`。当前 `run_experiment()` 注释了 `prepare_model_optimizer` 与 `train_model` 两步，直接加载 `assets/models/pretrain_rnn_ens.pt`（`history_horizon=32`、`forecast_horizon=8`、`ensemble_size=5`、2 层 256 维 GRU + 128 维状态/扩展/接触/终止 MLP 头），并读取 `assets/data/state_action_data_0.csv`（按终止索引过滤跨 reset 窗口，提供 45 维状态、12 维动作、8 维接触、1 维终止标签）执行 `train_policy()`（500 iterations，日志写入 `logs/`）。
3. **想象环境与惩罚机制（`scripts/envs/base.py` + `anymal_d_flat.py` + `scripts/policy_training.py`）：** `BaseEnv.imagination_step` 每步从 5 个集成头随机抽取 1 个成员或推进隐状态（`system_dynamics_model_ids`），同时记录 `epistemic_uncertainty`，并在 `_post_imagination_step` 中以 `uncertainty_penalty_weight * epistemic_uncertainty * step_dt` 叠加到想象奖励（`AnymalDFlatConfig` 默认 `-1.0`）；`AnymalDFlatEnv` 根据预测脚部接触更新 `last_air_time`/`current_air_time`，并按 `event_interval_range=[48, 96]` 施加随机基座速度推力扰动（x/y ∈ `[-0.5, 0.5]` m/s）。
4. **模型训练与自回归评估（`scripts/model_training.py`）：** 如取消 `train.py` 中的注释启用动力学重训，按 8:2 划分 train/test，优化 `state / sequence / bound / kl / extension / contact / termination` 7 项加权损失，并以 `eval_traj_noise_scale` 评估多步自回归相对误差。
5. **评测说明：** `readme.md` 给出的 `play.py` 示例路径属于 **Isaac Lab 任务注册表**调用方式，**本 Lite 仓内不包含** `play.py`；真机或仿真上回放需按指引使用 **完整 RWM 扩展**或 **Isaac Lab**。

---

## 与本仓库知识的关系

| 主题 | 关系 |
|------|------|
| [robotic_world_model 完整扩展归档](./leggedrobotics_robotic_world_model.md) | **Lite = 离线子集**；动力学预训练与在线微调在完整扩展中 |
| [Model-Based RL](../../wiki/methods/model-based-rl.md) | 离线模型基 RL（静态模型 + 想象 rollout）教学与复现入口 |
| [Isaac Gym / Isaac Lab](../../wiki/entities/isaac-gym-isaac-lab.md) | 策略 **部署/回放** 仍依赖 Isaac Lab 生态（README 自述） |

---

## 对 wiki 的映射

- 与完整仓共用 **`wiki/entities/robotic-world-model-eth-rsl.md`**，在文中分节对比 **Full vs Lite**。

---

## 外部参考（便于复核）

- [leggedrobotics/robotic_world_model_lite（GitHub）](https://github.com/leggedrobotics/robotic_world_model_lite)
- Li et al., *Robotic World Model…* [arXiv:2501.10100](https://arxiv.org/abs/2501.10100)
- Li et al., *Uncertainty-Aware Robotic World Model…* [arXiv:2504.16680](https://arxiv.org/abs/2504.16680)
