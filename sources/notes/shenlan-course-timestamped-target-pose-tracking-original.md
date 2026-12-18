# Timestamped Target Pose Filtering and Trajectory Tracking 一手资料归档

- **原文：** [作者或项目维护方资料](https://modernrobotics.northwestern.edu/chapters/chapter11/)
- **核对范围：** Modern Robotics 第 11 章任务空间运动控制；滤波补充参见站内 Kalman 形式化。这里的原文范围是命名章节或文档页面，不表示已阅完整课程或教材。
- **通读：** 未完成

先做时间对齐和失效检测，再用 Kalman 或适合 SO(3) 的状态估计抑制抖动；末端轨迹转换成关节参考前要处理支路、速度限制及奇异。

对 wiki 的映射：[目标位姿滤波与轨迹跟踪](../../wiki/methods/timestamped-target-pose-tracking.md)。
