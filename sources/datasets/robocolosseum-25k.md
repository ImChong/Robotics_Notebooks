# RoboColosseum 25K 官方真机策略评测轨迹

- **数据：** [RoboColosseum/RoboColosseum-25K](https://huggingface.co/datasets/RoboColosseum/RoboColosseum-25K) · [固定发布版本](https://huggingface.co/datasets/RoboColosseum/RoboColosseum-25K/tree/92ce78c1e34068547a8a7759736671081373316b)
- **发布方与版本：** RoboColosseum；2026-12-02 建库，2026-12-03 更新。数据卡许可 Apache-2.0。
- **通读：** 已完成
- **核对范围：** 官方数据卡全文、Hugging Face 发布元数据与文件清单；覆盖赛道切分、字段、隐私及局限，不把数据版本误当成论文修订。
- **对应节点：** [RoboColosseum](../../wiki/entities/paper-robocolosseum.md)。
- **原论文：** [arXiv:2611.02497](../papers/robocolosseum_arxiv_2611_02497.md)。
- **站点：** [官网核对](../sites/robocolosseum.md)。

数据共 26,472 条试验，包含失败。Open Track 23,996 条，Franka 10,907、YAM 10,535、SO-101 2,554；Fine-tune Track 2,476 条，G1 653 仅出现在该赛道。G1 的逐试验得分未随本包公开，不能按包重算该赛道成功率。Open Track 可用 episode 表检查实际成对覆盖、人工进度和偏好、动作空间与控制频率。实际闭环时间取 capture_timestamp，LeRobot 的 timestamp 是固定 FPS 的帧时间，不能用后者估算实际推理等待。自动人脸模糊有漏检风险，评估者使用化名。

只读抽查：用 PyArrow 解读固定版本 SO-101 的 `meta/robocolosseum/episodes.parquet`，确认 2,554 行、`action_space=joint_position`、`control_hz=30`，且有配对、偏好、进度与采集时间跨度字段。未播放或重新评估真机视频。
