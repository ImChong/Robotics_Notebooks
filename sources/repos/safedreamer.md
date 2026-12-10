# PKU-Alignment/SafeDreamer

> 来源归档（repo）

- **代码：** <https://github.com/PKU-Alignment/SafeDreamer>
- **核对快照：** [`529221f`](https://github.com/PKU-Alignment/SafeDreamer/tree/529221fccf35e28d570df4df87d9fc2cb9d867e3)
- **论文：** <https://arxiv.org/abs/2307.07176>（ICLR 2024）
- **开放状态：** 已开源基于 `embodied` / JAX 的 DreamerV3 安全世界模型扩展训练、评测、PID 拉格朗日规划与 80+ 预训练检查点。
- **核对范围：** `README.md`、`SafeDreamer/train.py`、`SafeDreamer/agent.py`、`SafeDreamer/behaviors.py`。
- **通读：** 已完成

## 核心入口与模块

- 主训练与评测入口：`SafeDreamer/train.py:main()` 解析参数与任务配置（Safety-Gymnasium / MetaDrive / Car-Racing），实例化 `PIDLagrangian(config)`、`Agent` 与 replay/env 并调度 `embodied.run.train()` / `train_eval()` / `eval_only()`。
- 安全世界模型与双模式规划：`SafeDreamer/agent.py:Agent` 维护 `WorldModel`（含代价解码器）、`task_behavior`（BSRP-Lag 后台安全策略）与 `expl_behavior`（OSRP / OSRP-Lag 对应的 `behaviors.py:PIDPlanner` 在线约束 CEM 轨迹优化），在 `Agent.policy()` 中按评估/训练模式选择输出动作并记录 Lagrange 乘子更新。

## 对 wiki 的映射

- [`wiki/entities/paper-sa-wm-482-safedreamer-safe-reinforcement-learning-with-wor.md`](../../wiki/entities/paper-sa-wm-482-safedreamer-safe-reinforcement-learning-with-wor.md)
