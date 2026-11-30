# RoboEvo²：LIBERO-PRO 发布权重 / LIBERO-PRO Checkpoints

- **类型：** 官方模型资产，不是独立论文
- **模型入口：** https://huggingface.co/Liukaikai/RoboEvo2
- **固定版本：** [b868e7b](https://huggingface.co/Liukaikai/RoboEvo2/tree/b868e7b47274684662f4f65353cc49b5c5d6a46f)
- **核对日期：** 2026-11-30
- **核对范围：** 完整阅读 Hugging Face 公开模型卡，并核对官方 API 的文件名、版本和访问字段，加上官方代码 README 的权重入口及部署前提。未申请访问、读取受限许可正文、下载或运行权重。
- **访问与许可：** 权重下载受门控，申请表要求说明组织、用途并确认仅作研究使用；模型卡自定义许可标签为 `upstream-pi05-gemma`，不能据此认定它是无条件开放权重。
- **通读：** 已完成

公开文件索引的根目录列有 `model.safetensors`，配有配置、转换记录及 `norm_stats.json`；`ppo/` 列七组条件权重，目录名分别为 `goal_position`、`goal_task`、`long_position`、`long_task`、`object_position`、`spatial_position`、`spatial_task`。这是代码 README 所指的 LIBERO-PRO 权重，并非论文 G1-D 条件的可下载模型。模型卡说明 `object_task` 的 PPO 没有优于起始策略，因此未发布该条件的 PPO 权重。文件仅供推理，不含优化器、训练状态，PPO 文件也不含价值头。

- [对应知识页](../../wiki/entities/paper-roboevo2-2611-34675.md)
- [源码与静态核对](../repos/roboevo2-2611-34675.md)
