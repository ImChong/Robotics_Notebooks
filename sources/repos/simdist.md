# SimDist：仿真蒸馏世界模型与快速真实适应 源码发布

- **代码：** https://github.com/CLeARoboticsLab/simdist
- **固定版本：** [b63f76ba01457b4df0954f88985a3a73a206ec17](https://github.com/CLeARoboticsLab/simdist/tree/b63f76ba01457b4df0954f88985a3a73a206ec17)
- **论文：** https://arxiv.org/abs/2603.15759v2
- **项目：** https://sim-dist.github.io/
- **核对范围：** README、实际训练/控制入口及核心调用；未运行GPU仿真或真机。
- **通读：** 已完成
- **核对日期：** 2026-12-29

## 运行入口

scripts/finetune_model.py Hydra 设 finetune=True 后 trainer.train；get_dataset、训练/测试分割，读取 heads 配置并通过 create_param_filter 与 nnx.DiffState 只求对应参数梯度；nnx.jit train_step 调 loss_fn、optimizer.update；config/finetune_model.yaml 指向 world_model_dynamics_only loss/head，MPPI Controller.run_control 调候选采样和 _calc_returns。公开 Go2 配套 ROS2 workspace。

## 发布边界

MIT仓库公开 Go2 训练、部署、微调入口、Go2 checkpoint 树；README 明示 manipulation code coming soon。未下载大权重或真实运行。冻结价值可能饱和或错误排序而限制上限；依赖特权仿真监督及覆盖广泛的候选动作。硬件速度不是人形验证。

- [论文](../papers/simdist.md) · [详情](../../wiki/entities/paper-simdist.md)
