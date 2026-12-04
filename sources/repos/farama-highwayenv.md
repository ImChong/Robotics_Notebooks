# Farama-Foundation/HighwayEnv

- **类型：** repo（Gymnasium 战术驾驶仿真环境）
- **正式来源：** [MIT 官方仓库](https://github.com/Farama-Foundation/HighwayEnv) · [项目文档归档](../sites/farama-highwayenv-docs.md)
- **核对版本：** [89f69e2cf7ce75a82e3881aa2785e496666c2b59](https://github.com/Farama-Foundation/HighwayEnv/tree/89f69e2cf7ce75a82e3881aa2785e496666c2b59)，源码声明版本 1.12.2。
- **公开内容：** 环境本体、可调动作/观测、DQN 脚本及 notebook；训练依赖外部 Stable-Baselines3。不把旧视频或示例写成默认发布的可对照权重。
- **核对范围：** `scripts/sb3_highway_dqn.py`、`AbstractEnv.reset/step/_simulate`、`DiscreteMetaAction`、`HighwayEnv` 与快速版本、道路与车辆推进接口。
- **验证：** 固定源码 CPU 离屏试跑，`highway-v0` 与 `highway-fast-v0` 使用 seed 11、零背景车、2 秒时限、两步 IDLE。每个决策步分别推进 15 / 5 个仿真步，两者第二步均因时限截断而非终止，观测为 5×5，输出 150×600×3 画面。未训练策略，不作为避撞或实车结果。
