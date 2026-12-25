# Building a Synthetic Motion Generation Pipeline for Humanoid Robot Learning
- **来源：** <https://developer.nvidia.com/blog/building-a-synthetic-motion-generation-pipeline-for-humanoid-robot-learning/>
- **作者：** Connor Smith、Peter Du（NVIDIA）
- **日期：** 2025-03-18（修订首发于 2025-01 的技术文章）
- **通读：** 已完成
- **核对范围：** 完整技术正文、流程图及图注；未运行示例、未复验视频展示。
- **核心：** GR00T-Teleop 提供模拟遥操作，Mimic 通过子任务标记及变换生成成功示范，Gen 用 Cosmos Transfer 和随机化增强外观，Isaac Lab/RoboMimic BC 消费数据。780k/6500h/11h 指生成；Franka 堆方块 1000 条示范、50 trial 仿真成功率 84%。训练 2K iterations、50 iterations/s 与约 0.5h 的计数未协调，不作独立吞吐估算。40% 增益宣传未经本文独立复现，以 N1 论文结果为准。
- **映射：** [GR00T-Mimic 蓝图](../../wiki/entities/gr00t-mimic-blueprint.md)
