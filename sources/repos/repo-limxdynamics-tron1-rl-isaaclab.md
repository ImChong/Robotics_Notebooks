# limxdynamics/tron1-rl-isaaclab：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/limxdynamics/tron1-rl-isaaclab
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、`README.md`、`README_cn.md`、`LICENCE`、`exts/bipedal_locomotion/setup.py`、`rsl_rl/setup.py`、`scripts/rsl_rl/train.py`、`scripts/rsl_rl/play.py`、`exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/agents/limx_rsl_rl_ppo_cfg.py`（pinned commit `5a71c21c15b18e48d235d4cfe06d5cd7b01f9778`）。
- **通读：** 已完成
- **核对的提交：** `5a71c21c15b18e48d235d4cfe06d5cd7b01f9778`
- **README：** https://github.com/limxdynamics/tron1-rl-isaaclab/blob/5a71c21c15b18e48d235d4cfe06d5cd7b01f9778/README.md
- **维护方短描述：** Isaac Lab reinforcement learning extension for TRON1 bipedal robots — sim-to-real locomotion policies
- **文档段落：** 入门指引、训练说明
- **核对结论：** 该仓库基于 IsaacLab 扩展模板与内置 `rsl_rl` v2.0.2（含 `MLP_Encoder` 速度估计器）为逐际动力 TRON1 双足机器人提供平地与地形运动控制 RL 训练及模型导出管线。通过环境变量 `ROBOT_TYPE` 区分点足 `PF_TRON1A`（6 维关节位置动作）、平足 `SF_TRON1A`（8 维关节位置动作）与轮足 `WF_TRON1A`（6 腿位置 + 2 轮速度动作）三种形态及对应 USD 资产。主运行入口为 `scripts/rsl_rl/train.py` 与 `scripts/rsl_rl/play.py`（后者支持导出 JIT 与 ONNX 策略及编码器），仓库未附带预训练权重或硬件部署运行时。根 `LICENCE` 与 `README.md` 声明 Apache-2.0，但子包 `exts/bipedal_locomotion/setup.py` 声明 `MIT`、`rsl_rl/setup.py` 声明 `BSD-3`，二次分发前需逐包复核。
- [README.md](https://github.com/limxdynamics/tron1-rl-isaaclab/blob/5a71c21c15b18e48d235d4cfe06d5cd7b01f9778/README.md)
- [scripts/rsl_rl/train.py](https://github.com/limxdynamics/tron1-rl-isaaclab/blob/5a71c21c15b18e48d235d4cfe06d5cd7b01f9778/scripts/rsl_rl/train.py)
- [scripts/rsl_rl/play.py](https://github.com/limxdynamics/tron1-rl-isaaclab/blob/5a71c21c15b18e48d235d4cfe06d5cd7b01f9778/scripts/rsl_rl/play.py)
- [exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/agents/limx_rsl_rl_ppo_cfg.py](https://github.com/limxdynamics/tron1-rl-isaaclab/blob/5a71c21c15b18e48d235d4cfe06d5cd7b01f9778/exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/agents/limx_rsl_rl_ppo_cfg.py)
