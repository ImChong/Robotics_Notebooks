# MuammerBay/isaac_so_arm101：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/MuammerBay/isaac_so_arm101
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓库主页与 `e4624dea075b00a36dbc66bebd531d191c92e8cd` 提交下的 `README.md`、`pyproject.toml`、`src/isaac_so_arm101/robots/trs_so101/so_arm101.py`、`src/isaac_so_arm101/tasks/reach/__init__.py`、`src/isaac_so_arm101/tasks/lift/__init__.py` 与 `src/isaac_so_arm101/scripts/rsl_rl/train.py`。
- **通读：** 已完成
- **核对的提交：** `e4624dea075b00a36dbc66bebd531d191c92e8cd`
- **README：** https://github.com/MuammerBay/isaac_so_arm101/blob/e4624dea075b00a36dbc66bebd531d191c92e8cd/README.md
- **维护方短描述：** Isaac Lab external project for SO-ARM100/101 arm robot.
- **文档段落：** Installation、Quickstart、Reaching、Sim2Real Transfer、Citation
- **核对结论：** 该仓库（BSD-3-Clause 许可，v1.2.0）是基于 NVIDIA Isaac Lab 2.3.0 / Isaac Sim 5.1.0 的 SO-ARM100 与 SO-ARM101 机械臂强化学习外部扩展工程（使用 `uv` 与 Python 3.11 管理，依赖 `torch==2.7.0` 与 `rsl-rl-lib>=3.0.1`）。资产配置 `SO_ARM100_CFG` 与 `SO_ARM101_CFG` 从本地 URDF/STL 生成仿真关节体并配置隐式 PD 执行器（`arm` 与 `gripper`）；任务模块通过 Gymnasium 注册了 `Isaac-SO-ARM100/101-Reach-v0` 与 `Lift-Cube-v0` 等 `ManagerBasedRLEnv` 环境，并提供 `train`、`play`、`list_envs`、`zero_agent` 与 `random_agent` CLI 脚本入口。文档标注 `Sim2Real Transfer` 章节仍处于在建（Work in progress）状态。
- [README.md](https://github.com/MuammerBay/isaac_so_arm101/blob/e4624dea075b00a36dbc66bebd531d191c92e8cd/README.md)
- [pyproject.toml](https://github.com/MuammerBay/isaac_so_arm101/blob/e4624dea075b00a36dbc66bebd531d191c92e8cd/pyproject.toml)
- [src/isaac_so_arm101/robots/trs_so101/so_arm101.py](https://github.com/MuammerBay/isaac_so_arm101/blob/e4624dea075b00a36dbc66bebd531d191c92e8cd/src/isaac_so_arm101/robots/trs_so101/so_arm101.py)
- [src/isaac_so_arm101/scripts/rsl_rl/train.py](https://github.com/MuammerBay/isaac_so_arm101/blob/e4624dea075b00a36dbc66bebd531d191c92e8cd/src/isaac_so_arm101/scripts/rsl_rl/train.py)
