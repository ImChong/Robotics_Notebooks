# Google DeepMind DQN 3.0：Nature 2015 官方实现

- **类型：** repo（Lua/Torch 历史实现，仓库已归档）
- **固定版本：** [9d9b1d13a2b491d6ebd4d046740c511c662bbe0f](https://github.com/google-deepmind/dqn/tree/9d9b1d13a2b491d6ebd4d046740c511c662bbe0f)
- **论文：** [Human-level control through deep reinforcement learning](../papers/human-level-control-drl-2015.md)
- **许可证：** [Limited License](https://github.com/google-deepmind/dqn/blob/9d9b1d13a2b491d6ebd4d046740c511c662bbe0f/dqn/LICENSE)；仅限用于研究评估这篇论文主张的学术用途，禁止商业用途，不是宽松开源许可证。
- **运行入口：** README 给出 `./run_cpu <game name>` 和 `./run_gpu <game name>`；要求 LuaJIT、Torch 7、nngraph、Xitari、AleWrap 和用户自备的相应游戏 ROM。
- **核对范围：** 2026-12-04 阅读 README、`run_cpu`、`dqn/train_agent.lua`、`dqn/NeuralQLearner.lua` 与许可；训练及整套 Atari 评测未复跑。
