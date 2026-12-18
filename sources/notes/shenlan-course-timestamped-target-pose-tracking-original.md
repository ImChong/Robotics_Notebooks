# Timestamped Target Pose Filtering and Trajectory Tracking 一手资料归档

- **原文：** [作者或项目维护方资料](https://modernrobotics.northwestern.edu/nu-gm-book-resource/11-3-motion-control-with-velocity-inputs-part-3-of-3/)
- **核对范围：** 通读 Lynch/Park 官方 11.3 第 3 部分任务空间跟踪讲稿，核对 SE(3) 对数误差、伴随变换、前馈+PI 及雅可比反解。对照站内已有 KF 原文归档；时间有效性门控是本页工程设计，不归为教材公式。
- **通读：** 已完成

先做时间对齐和失效检测，再用 Kalman 或适合 SO(3) 的状态估计抑制抖动；末端轨迹转换成关节参考前要处理支路、速度限制及奇异。

对 wiki 的映射：[目标位姿滤波与轨迹跟踪](../../wiki/methods/timestamped-target-pose-tracking.md)。

- **滤波相关原文归档：** [Barfoot 状态估计](../books/barfoot_state_estimation_2ed.md)。

## 全文复核

先把参考扭量用伴随变换转到实际末端系，再叠加李代数误差的反馈，并经雅可比（伪）逆转成关节速度。时间戳门控与滤波属于该控制器的上游；滤过的参考不代表闭环已跟住。
