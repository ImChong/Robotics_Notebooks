# BadmintonLab-Motion：FreeStrike 作者公开的参考实现

- **类型：** 官方代码
- **仓库：** [ailab-pku/BadmintonLab-Motion](https://github.com/ailab-pku/BadmintonLab-Motion)，[固定提交 e297347](https://github.com/ailab-pku/BadmintonLab-Motion/tree/e297347f8296d5238823dc1e13de771a4e5abfd4)
- **论文：** [原文归档](../papers/freestrike-arxiv-2612-26546.md)
- **许可：** 根 LICENSE MIT；Isaac Lab 派生文件有 BSD-3-Clause 文件头，Unity Asset Store Badminton Extra Motions / Booster assets 各自许可另核查。
- **核对日期：** 2026-12-24
- **核对范围：** README、LICENSE、244 个跟踪文件清单；训练/回放、Gym 注册、环境/配置、MDP observation/reward/event、shot_experiment_cfg、AMP runner/algorithm、motion loader 源码；32 个 Python 文件 AST 解析通过。未运行 Isaac Lab 或实际 GPU，demo 未逐帧复验。
- **通读：** 已完成

## 开放范围与源码流程

- Isaac Lab 2.2.1 / Isaac Sim 5.0.0.0 / rsl-rl-lib 3.0.1 / PyTorch 2.7.0；已有 Isaac Lab env 中 `pip install -e source/badmintonlab_motion`，`scripts/list_envs.py` 查注册；`scripts/rsl_rl/train.py --task BadmintonLab-Motion --headless` 另有 Clear/Drop/Lift；`play.py --task ... --checkpoint /path/to/model.pt` 支持视频。提供 T1/T2 URDF/XML/mesh、球环境及 NPZ（实际 T1/T2 各 20，README 各 23 个预览不等同 NPZ 数）；示例 NPZ 含 fps、dof_pos、base_pos、root_rot。`demo/t1/demo.mp4`、`demo/t1/deploy.mp4` 是展示视频；固定 commit 未见 `.pt`/`.onnx` 权重、真机 ROS2 tracker/controller、完整重定向工具、论文 84 条日志及完整 bank/评估脚本。
- `train.py` 启动 AppLauncher，导入 `badmintonlab_motion.tasks` 后 Hydra 解 Gym config；`gym.make` → `RslRlVecEnvWrapper` → `AMPOnPolicyRunner.learn`（可加载/冻结独立判别器）。`BadmintonLabMotionEnv.step` 处理 action，4×5 ms 子步注入二次阻力/重力与 simulator step；控制步后 `_update_hit_state`、`_update_fault_state`、`_update_approach_state`、`_post_physics_step_hook`→termination/reward→reset→observation manager。`mdp/rewards.py::_event_scale` 抵消 dt；`AMPOnPolicyRunner.save` 原子写 `.pt`。
- `amp_motion.ReferenceMotionDataset` 读取任务 NPZ glob，xyzw→wxyz、有限差分、body velocity；四帧 T1 208 维。`AMPPPO.process_env_step` 由 extras 计算 style reward×0.02；默认 256 samples/step、16 rollout 更新、8 rollout buffer；`update` 先判别器再 PPO。`play.py` load→policy→env.step 仿真回放，不是 ROS2 实机。

## 与论文默认 receive 版本的实质差异

- `ObservationsCfg.PolicyCfg` 的 heading unit vector 2、root 3、7 组三维球/拍位置或速度、3 组 base linear/angular velocity 与 gravity，加 69 关节/动作特征，配置推算 104 维；论文默认 94 维（yaw 标量与五帧球历史，无显式拍位/球速度）。不可混用权重。
- `RewardsCfg` 默认接近 [1.5,2.0] m，weight 1，σ=0.45；`_update_approach_state` 仅 robot half x<0 控制步上采样。论文 [0.30,1.30] m、weight 3、σ=1、无水平过滤、物理子步碰前几何。`root_state_valid_factor` 额外检查 yaw ±90°；`dynamic_outgoing_velocity_reward` 基于 `_has_hit`、下一步与根状态及网柱/网高半空间、target speed 10 m/s，未调用/复用 `hit_bonus` 的拍面谓词。不可宣称已原样实现论文式(4)拍面门控。
- `shot_experiment_cfg.py` Clear/Drop 有不同喂球配置；`mdp/events.py` batched RK4 shooting、有限差分 Jacobian、4096 cache，非附录 C 四类离线 banks/双步长 semi-implicit Euler 校验；默认 runner std 1.0、save 500（论文 0.25/1000）。源码 `_pre_step_hook` 和 `_post_physics_step_hook` 均滚动 AMP 历史，不能直接当作文中每控制步一次。
- 因此公开的是可运行设计的参考训练/回放实现，精确论文实验与 94-D 真机复现尚缺配置、权重及日志，未作 GPU 或真机验证。

## 对 wiki 的映射

- [FreeStrike](../../wiki/entities/paper-freestrike.md)
