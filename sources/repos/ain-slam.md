# ain_slam 官方 LiDAR-IMU 里程计与 SLAM

- **仓库：** https://github.com/RyuYamamoto/ain_slam
- **固定提交：** [7d9dda9](https://github.com/RyuYamamoto/ain_slam/tree/7d9dda993e3884adb685cc29552914e2e7098149)
- **核对范围：** README，docs/lio-accuracy/experiments.md 与 performance.md（完整表），ROS 节点输入验证、处理线程及回环 worker，配置与基准脚本入口。12个 Python 文件 AST 核验。
- **通读：** 已完成
- **开放范围：** Apache-2.0 C++20 ain_core、ain_lio、ain_slam_3d、ROS 2 Jazzy launch/benchmark，独立 LIO 例程；演示资产需遵守 docs/demos/NOTICE。无另行确认的项目论文。

README 未列数值表，但同提交 accuracy 文档有实际作者报告：01 历史开启 ATE 587.953→366.359mm、回访RMSE859.014→204.935mm，15,302 scans/15,290 poses；06 同配置输出相同。以同时间戳比较 01 三者 ATE 366.359/362.163/362.060mm（ain_lio/FAST-LIO/DLIO），非全局回环效果。完整1×播放单次 callback-to-publication p95 141.06ms 与 processing-to-publication 36.51ms 不同。01 片段配对测试 p95 36.601→33.809ms（回调到发布，中位数），完整序列不是相同负载。历史默认关闭，不能把选配成绩当默认。

- **对 wiki 的映射：** [ain_slam](../../wiki/entities/ain-slam.md)
