# felipemohr/IsaacLab-Quadruped-Tasks：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/felipemohr/IsaacLab-Quadruped-Tasks
- **入库日期：** 2026-12-10
- **核对范围：** `README.md`、`pyproject.toml`、`exts/omni.isaac.lab_quadruped_tasks/setup.py`、`exts/omni.isaac.lab_quadruped_tasks/omni/isaac/lab_quadruped_tasks/cfg/quadruped_env_cfg.py`、`robots/go2/__init__.py`、`scripts/rsl_rl/train.py`、`scripts/rsl_rl/play.py`、`scripts/rsl_rl/cli_args.py`、`train_tasks.sh`（提交 `6d2f0b39c162330f9697db132238b64855cb6ae3`）。
- **通读：** 已完成
- **核对的提交：** `6d2f0b39c162330f9697db132238b64855cb6ae3`
- **README：** https://github.com/felipemohr/IsaacLab-Quadruped-Tasks/blob/6d2f0b39c162330f9697db132238b64855cb6ae3/README.md
- **维护方短描述：** Quadruped Tasks extension based on Isaac Lab
- **文档段落：** 任务矩阵、Isaac Sim/Isaac Lab 安装、RSL-RL 训练与推理、预训练模型说明
- **核对结论：** 该仓库是一个遵循 MIT 协议的 Isaac Lab（v1.4.0 / Isaac Sim 4.2.0）独立扩展包 `omni.isaac.lab_quadruped_tasks`，面向 ANYmal D、Unitree Go2 与 Boston Dynamics Spot 三种四足机器人注册了平地盲走、崎岖地形盲走、楼梯盲走、崎岖地形视觉与楼梯视觉共 5 类（含 `-Play-v0` 共 30 个 Gym 环境 ID）强化学习运动控制任务。环境基于 `ManagerBasedRLEnvCfg` 组合 `RayCasterCfg` 地形高程扫描、接触传感器与速度指令 MDP 项，训练与推理入口 `scripts/rsl_rl/train.py` 与 `play.py` 经 `RslRlVecEnvWrapper` 调用 `rsl_rl.runners.OnPolicyRunner` 执行 PPO 训练并在回放时自动导出 `policy.onnx`。仓库还随附三种机器人在上述五类任务下训练至 8k 迭代的 `.pt` 检查点与 `.onnx` 策略文件（位于 `models/`）。
- [README.md](https://github.com/felipemohr/IsaacLab-Quadruped-Tasks/blob/6d2f0b39c162330f9697db132238b64855cb6ae3/README.md)
- [exts/omni.isaac.lab_quadruped_tasks/omni/isaac/lab_quadruped_tasks/cfg/quadruped_env_cfg.py](https://github.com/felipemohr/IsaacLab-Quadruped-Tasks/blob/6d2f0b39c162330f9697db132238b64855cb6ae3/exts/omni.isaac.lab_quadruped_tasks/omni/isaac/lab_quadruped_tasks/cfg/quadruped_env_cfg.py)
- [scripts/rsl_rl/train.py](https://github.com/felipemohr/IsaacLab-Quadruped-Tasks/blob/6d2f0b39c162330f9697db132238b64855cb6ae3/scripts/rsl_rl/train.py)
- [scripts/rsl_rl/play.py](https://github.com/felipemohr/IsaacLab-Quadruped-Tasks/blob/6d2f0b39c162330f9697db132238b64855cb6ae3/scripts/rsl_rl/play.py)
