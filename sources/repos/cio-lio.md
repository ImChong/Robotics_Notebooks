# CIO-LIO：协方差感知激光惯性里程计 | Covariance Informed Optimization LiDAR-Inertial Odometry

- **类型：** repo
- **原文：** [Jacopo Cioni 的项目仓库](https://github.com/Cionix90/cio_lio)，固定到 [096b232](https://github.com/Cionix90/cio_lio/tree/096b23239273122b9f2d73c26e38d586392f95d6)。CIO-LIO 起源于 RKO-LIO；计算协方差的局部体素地图基于 Bonxai。
- **核对范围：** 固定提交的 README、配置、ROS 与 Python 文档、正式基准协议及全表、逐次 CSV、C++ 的预处理、配准、地图和协方差更新、ROS 入口及许可说明。
- **通读：** 已完成
- **开放范围：** C++ 核心、ROS 2 节点、Python 绑定、测试、基准文档和结果 CSV 已公开。仓库主许可 Apache-2.0，派生文件及第三方许可见 NOTICE 和 THIRD_PARTY_LICENSES。
- **资料边界：** 未找到作者发布的独立 CIO-LIO 论文。仓库中链接的 [arXiv:2512.14428](https://arxiv.org/abs/2512.14428) 为 Odyssey 数据集，[arXiv:2112.08854](https://arxiv.org/abs/2112.08854) 为 Newer College 多传感器数据扩展，均不是 CIO-LIO 的论文。

| 入口 | 针对该版本的源码核对 |
|---|---|
| `cio_lio_ros/launch/odometry.launch.py` | 配置 ROS 2 online、可选 IMU 频率输出，或离线读取 rosbag。 |
| `cio_lio_ros/src/threaded_node.cpp` | 缓存 IMU / LiDAR，以扫描尾时刻检查 IMU 覆盖；预处理队列和里程计队列分工，跨帧依赖以状态提交为准。 |
| `cio_lio_core/src/lio.cpp` | `preprocess` 做范围过滤、IMU 预积分和带时间戳体素采样；`align_and_update` 迭代配准、在旧地图上求协方差、提交状态并更新地图。 |
| `cio_lio_map/src/covariance_informed_cell.cpp`、`bonxai_local_map.cpp` | 局部体素统计选择平面或高斯形式，以按点查询的方式生成加权残差；按距离维护局部地图。 |
| `cio_lio_core/src/pose_covariance.cpp`、`cio_lio_ros/src/base_node.cpp` | 重用已接受的配准关联，考虑去畸变 IMU 误差；弱可观方向方差有上界；发布时把状态中的本体扰动表示旋转到里程计轴向。短窗/长窗漂移另存。 |
| `python/cio_lio/cli.py`、`lio_pipeline.py`、`lio.py` | 从录制数据读入 IMU 与扫描，经 pybind 调同一 C++ 核心；不是另一套实时 ROS 实现。 |

已用 Python 从 [逐次 CSV](https://github.com/Cionix90/cio_lio/blob/096b23239273122b9f2d73c26e38d586392f95d6/docs/_static/benchmark/runs.csv) 独立汇总 70 条记录（5 配置 × 14 流），复核中位数和发散次数。这不是独立重新回放；本次未构建或运行 ROS、未连接实机。性能原始版本是 `332397a`，区别于本次源码审计的提交。

- **对 wiki 的映射：** [CIO-LIO](../../wiki/entities/cio-lio.md)
