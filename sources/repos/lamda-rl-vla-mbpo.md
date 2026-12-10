# LAMDA-RL/VLA-MBPO

> 来源归档（repo）

- **代码：** <https://github.com/LAMDA-RL/VLA-MBPO>
- **核对快照：** [`5e2b210`](https://github.com/LAMDA-RL/VLA-MBPO/tree/5e2b210e21d92df30ff1216d6590297aa6f4e637)（经由作者主页与 `LAMDA-RL/VLA-MBPO` 核对）
- **论文：** <https://arxiv.org/abs/2603.20607> · [项目页](https://rhx11111.github.io/VLA-MBPO/)
- **开放状态：** 已开源基于 OpenPI 的 LIBERO Flow-Noise PPO 策略训练入口、Bagel 世界模型微调与 WebSocket 服务、`libero_client/` 环境服务以及示范权重。
- **核对范围：** `README.md`、`scripts/train_libero_rl.py`、`world_model/world_model_client/websocket_world_model_server.py`、`src/openpi/training/{libero_env.py,libero_rl_utils.py,rl_env.py}`。
- **通读：** 已完成

## 核心入口与模块

- 世界模型服务端：`world_model/world_model_client/websocket_world_model_server.py:main()` 启动 `WebsocketWorldModelServer`，通过 `WorldModelInferenceServer.handle_request()` 提供 `edit`（交错视角未来帧生成）与 `understand`（二值奖励判定）两类能力。
- 策略优化主循环：`scripts/train_libero_rl.py:main()` 连接 `WebsocketWorldModelServer` 与 `LiberoRLEnvironment`，在 `should_refill_buffer()` 触发时调用 `_libero_rl_utils.refill_trajectory_buffer()` 做真实/想象分支 rollout 写入 `TrajectoryBuffer`，再由 `jax.jit(ppo_train_step)` 更新 actor 与 critic 价值头。

## 对 wiki 的映射

- [`wiki/entities/paper-rcl-2603-20607-towards-practical-world-model-based-reinforcemen.md`](../../wiki/entities/paper-rcl-2603-20607-towards-practical-world-model-based-reinforcemen.md)
