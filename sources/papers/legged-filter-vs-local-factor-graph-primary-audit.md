# 递归滤波与滑窗估计：三项一手原文

- **通读：** 已完成
- [Hartley 等，Contact-Aided Invariant Extended Kalman Filtering for Legged Robot State Estimation，arXiv:1805.10410v1](https://arxiv.org/abs/1805.10410v1)：§III-D 接触/惯性可观测性、§IV IMU 偏置、§V 接触切换、§VI Cassie 实验，与四元数 EKF 的特定对照并非全算法排序。
- [Qin 等，VINS-Mono，arXiv:1708.03852v1](https://arxiv.org/abs/1708.03852v1)：§IV–V 预处理和启动、§VI-D–F 边缘化与两类输出频率、§VII–VIII 重定位与 4 自由度图；全局位姿图与本地滑窗不是同一求解周期。
- [Shan 等，LIO-SAM，arXiv:2007.00258v3](https://arxiv.org/abs/2007.00258v3)：§III–V 因子图与局部关键帧；§VI 以选定传感器、平台和实测轨迹报告结果。关键帧附近匹配不等于每次在全局点云重匹配。
- **范围：** 对照三份作者预印本原文，不以旧索引作原文，也不声明不同传感器/平台上的速度或精度可直接横比。未运行源码或设备测试。
