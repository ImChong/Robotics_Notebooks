# HybridRobotics/whole_body_tracking：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/HybridRobotics/whole_body_tracking
- **入库日期：** 2026-12-10
- **核对范围：** `README.md`、`pyproject.toml`、`source/whole_body_tracking/setup.py`、`scripts/csv_to_npz.py`、`scripts/replay_npz.py`、`scripts/upload_npz.py`、`scripts/rsl_rl/train.py`、`scripts/rsl_rl/play.py`、`scripts/rsl_rl/cli_args.py`、`source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py` 与 `utils/my_on_policy_runner.py`。
- **通读：** 已完成
- **核对的提交：** `9db915838b17785c6fec90c91fe80b95b147e1bd`
- **README：** https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/README.md
- **文档段落：** 入门指引
- **核对结论：** 该仓库是 BeyondMimic 论文（arXiv:2508.08241）在 Isaac Sim 4.5.0 与 Isaac Lab 2.1.0 上的全身动作跟踪强化学习训练代码库，**目前上游仓库已归档（`archived: True`）并声明停止维护**，后续跟踪任务已迁移至基于 MuJoCo-Warp 的 `mujocolab/mjlab`。系统围绕 WandB Artifacts Registry 管理参考动作与训练检查点：`scripts/csv_to_npz.py` 将重定向 CSV 动作经 Isaac Lab 正向运动学插值为 50 Hz 的 `motion.npz` 并上传至 WandB Registry，`scripts/rsl_rl/train.py` 从 Registry 拉取动作并基于 `TrackingEnvCfg`（非对称观测含特权 Critic、DeepMimic 指数跟踪奖励、域随机化事件与锚点/末端终止条件）和 `MotionOnPolicyRunner` 执行 PPO 训练（保存时自动导出带元数据的 ONNX），`scripts/rsl_rl/play.py` 则支持回放并导出 `policy.onnx` 供下游 C++ 部署仓库使用。仓库采用 MIT 许可，运行需额外从 GCS 拉取 `unitree_description.tar.gz` 资产包。
- [source/whole_body_tracking/setup.py](https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/source/whole_body_tracking/setup.py)
- [scripts/csv_to_npz.py](https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/scripts/csv_to_npz.py)
- [scripts/rsl_rl/train.py](https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/scripts/rsl_rl/train.py)
- [source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py](https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py)
