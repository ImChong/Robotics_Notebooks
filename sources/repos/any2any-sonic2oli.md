# Any2Any SONIC G1 → Oli：官方实现归档

- **仓库：** [Ming827/any2any_sonic2Oli](https://github.com/Ming827/any2any_sonic2Oli)，由 [作者项目页](https://any2any.top/) 链出。
- **静态核查：** [固定快照](https://github.com/Ming827/any2any_sonic2Oli/tree/fd8624fe07e4cd85bb82f0a2186d81c230b3963c)。README 标注代码 Apache-2.0，下载的 SONIC 权重另按 NVIDIA Open Model License；权重不随 Git 提供。
- **范围：** 31-DoF Oli 的 Isaac Lab 训练入口，包含预训练 SONIC + LoRA 与 scratch 配置，不代表论文所有机体组合均已发布。
- **入口：** [train_agent_trl.py](https://github.com/Ming827/any2any_sonic2Oli/blob/fd8624fe07e4cd85bb82f0a2186d81c230b3963c/train_agent_trl.py)；Hydra 配置、环境及预训练 actor/critic 权重映射，再接 LoRA 与 PPO trainer。需要外置 SONIC 训练 checkpoint 和重定向运动数据；ONNX 部署文件不能代替训练 checkpoint。
- **核查边界：** 未下载权重或运行训练 / 真机。论文：[Any2Any v3](https://arxiv.org/abs/2605.23733v3)。
