# Multitask DiT Policy：LeRobot 中的语言条件扩散 Transformer 策略：固定原文核对

- **类型：** 项目或发布者原文
- **原文：** <https://brysonkjones.substack.com/p/dissecting-and-open-sourcing-multitask-diffusion-transformer-policy>
- **核对范围：** 作者博客的动机、编码器、动作序列、损失目标、训练经验和开源范围
- **通读：** 已完成

作者的复现把 2D 图形 DiT 主干转为 1D 动作序列，并同时实现传统扩散与 flow matching；LeRobot 集成版与独立仓并非所有功能一致。

这是第三方复现而非 TRI/BD 官方模型；个别训练耗时是作者经验，缺标准消融。
