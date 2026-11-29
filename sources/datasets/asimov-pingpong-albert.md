# Albert 乒乓球平衡真机记录

- **数据：** [作者发布的 LeRobot v3 数据集](https://huggingface.co/datasets/cetiennec/asimov-pingpong-albert/tree/ebe32af4f72c08d33609066290a04efd2f7304f9)
- **版本：** `ebe32af4f72c08d33609066290a04efd2f7304f9`
- **许可证：** Apache-2.0（数据卡）
- **核对范围：** 固定版本数据卡全文、`meta/info.json`、主 Parquet 表的 `episode_index`、`frame_index`、`timestamp`、`balancing` 四列。核对结构和时长，不把日志标记当成逐帧画面人工判定。
- **通读：** 已完成

## 覆盖与复算

- 12 段、34,812 个控制采样行，标称 50 Hz。含头部 RGB、关节与惯性量、球位置估计、策略输出、实际发送的关节目标与闭环平衡标记。头部原始观测约 22 fps，数据表每个控制步保存最近帧，不能把采样行当作独立相机帧。
- 固定版本主表按 episode 和 frame 排序。以标记为真行数除以 50 计算累计，以最长连续真值段的行数除以 50 计算单段。第 5 段 PPO 为 57.20 / 56.26 秒，第 0 段 MPC 为 59.84 / 59.84 秒，分别与卡片四舍五入后的数值一致。
- 同一个 v3 PPO 检查点的 6 段公开日志，累计平衡时长从 5.64 到 57.20 秒。数据集没有声明随机抽样或配对试验，不能把范围用于统计泛化结论。
- [源码与模型归档](../repos/asimov-pingpong-balance.md) · [Wiki 详情](../../wiki/entities/asimov-pingpong-balance.md)
