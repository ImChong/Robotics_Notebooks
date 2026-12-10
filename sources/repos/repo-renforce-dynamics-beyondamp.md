# Renforce-Dynamics/beyondAMP：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/Renforce-Dynamics/beyondAMP
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、`README.md`、`scripts/factoryIsaac/train.py`、`scripts/factoryIsaac/argtool.py`、`scripts/factoryMjlab/train.py`、`source/beyondAMP/beyondAMP/isaaclab/rsl_rl/amp_wrapper.py`、`source/rsl_rl_amp/rsl_rl_amp/runners/amp_on_policy_runner.py`（pinned commit `cee88cdc0958c417e316f9452f802e25a71bc289`）。
- **通读：** 已完成
- **核对的提交：** `cee88cdc0958c417e316f9452f802e25a71bc289`
- **README：** https://github.com/Renforce-Dynamics/beyondAMP/blob/cee88cdc0958c417e316f9452f802e25a71bc289/README.md
- **维护方短描述：** beyondAMP provides a unified pipeline to integrate Adversarial Motion Priors (AMP) into any IsaacLab robot setup, with minimal modifications…
- **文档段落：** 入门指引、训练说明、数据入口说明
- **核对结论：** 该仓库为面向人形机器人对抗运动先验（AMP）的统一训练代码库，同时适配 IsaacLab（PhysX）与 `mjlab`（MuJoCo-Warp）双仿真后端。核心结构分为任务扩展（`source/amp_tasks` 与 `source/amp_tasks_mjlab`）、AMP 封装与动作数据集模块（`source/beyondAMP`，含 `AMPEnvWrapper`、`MotionDataset`、`WeightedMotionDataset`）以及独立扩展的强化学习算法库（`source/rsl_rl_amp`，实现 `AMPOnPolicyRunner`、`AMPPPO`、`AMPPPOWeighted`、`ASEPPO`、`GAILPPO` 与 `AMPDiscriminator`）。两套后端分别从 `scripts/factoryIsaac/train.py` 与 `scripts/factoryMjlab/train.py` 启动。仓库根目录无顶层 `LICENSE` 文件，子包 `setup.py` 声明 `BSD-3-Clause`，且第三方目录含 `beyondMimic` 与 `sim2simlib`。
- [README.md](https://github.com/Renforce-Dynamics/beyondAMP/blob/cee88cdc0958c417e316f9452f802e25a71bc289/README.md)
- [scripts/factoryIsaac/train.py](https://github.com/Renforce-Dynamics/beyondAMP/blob/cee88cdc0958c417e316f9452f802e25a71bc289/scripts/factoryIsaac/train.py)
- [scripts/factoryMjlab/train.py](https://github.com/Renforce-Dynamics/beyondAMP/blob/cee88cdc0958c417e316f9452f802e25a71bc289/scripts/factoryMjlab/train.py)
- [source/rsl_rl_amp/rsl_rl_amp/runners/amp_on_policy_runner.py](https://github.com/Renforce-Dynamics/beyondAMP/blob/cee88cdc0958c417e316f9452f802e25a71bc289/source/rsl_rl_amp/rsl_rl_amp/runners/amp_on_policy_runner.py)
