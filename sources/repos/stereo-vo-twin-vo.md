# Stereo_VO / twin_vo — 官方源码与课程

- **原文：** [项目仓库](https://github.com/Tim-HW/Stereo_VO) · [固定提交 e5363042](https://github.com/Tim-HW/Stereo_VO/tree/e5363042edb3b7498fa57ffb9d2caa90ebd26bef) · [课程](https://tim-hw.github.io/Stereo_VO/)
- **资料类型：** MIT 开源仓库、官方课程
- **代码：** https://github.com/Tim-HW/Stereo_VO
- **核对范围：** README、课程入口和 0–10 模块（位姿、双目几何、FAST、KLT、匹配、PnP、评测、因子图、BA、ROS2、Schur），源码 twin_vo 前端/后端、stereo_odometry.cpp、stereo_vo_node.cpp、kitti_runner.cpp；未运行 C++ 或 KITTI。
- **通读：** 已完成
- **核查日期：** 2026-12-23
- **对应节点：** [Stereo_VO](../../wiki/entities/stereo-vo-twin-vo.md)

## 原文要点

实现从已校正双目帧恢复米制位姿，滑窗局部 BA 增强一致性，不是含全局回环的 SLAM。ROS2 输出相机光学坐标相对起始位姿，机器人 body 坐标需外参变换。KITTI 00 离线 4 核 AMD Ryzen AI 7 350：55 FPS、0.98% 平移漂移；ROS JPEG 10 Hz 输入链路 24 ms/帧；不能把这两者混为实时控制频率。01 高速公路失败（40.8% 漂移，145/1101 帧 PnP 未得运动，路径估计短约三分之一）。课程配 C++ 实验、预测题与交互图，可从几何逐步到优化；最后的 glass-core 是外部依赖。
