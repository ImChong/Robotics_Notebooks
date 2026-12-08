# HABIT：数据与策略训练仓库

- **类型：** repo
- **固定源码：** [53cc9faa7e4461eb60118200a4806972a8d303aa](https://github.com/HABIT-dataset/HABIT-policy-training/tree/53cc9faa7e4461eb60118200a4806972a8d303aa)
- **固定数据：** [Hugging Face configinc/HABIT](https://huggingface.co/datasets/configinc/HABIT/tree/bae97d251907743f8fb6db7e70c61d361df4dc1e)，公开、无需申请，卡片标注 CC BY 4.0；未批量下载含人物影像的视频。
- **许可：** 两个 vendored 上游保留各自 Apache-2.0 许可；README 声明适配代码沿用相同条款。数据许可证不自动替代基座权重及第三方资源条款。
- **通读：** 已完成

## 核对记录

数据卡列出 10,563 回合、164.19 小时、5.91 M 帧、60 项任务，有 `sample` 与 `full` 两个 LeRobot v2 配置。适配代码按 3 个机器人侧视图消费 14 维状态与 14 维动作（两臂各为位置、旋转、夹爪）；完整数据有额外的 2 个含人视角。双臂动作按训练适配器的约定为末端增量，不能直接作为其它本体的关节指令。

核对 README、`PI05/local_training/train_local.py` 与两条 `Gr00t-N1.6/examples/HABIT/` 启动路径：π0.5 小样默认 10 回合、200 步；GR00T 单卡脚本需指定本地数据路径与模态配置，并非开箱即有论文微调权重。
