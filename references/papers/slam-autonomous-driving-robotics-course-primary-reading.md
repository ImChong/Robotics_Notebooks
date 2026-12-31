---
type: reference_page
status: complete
summary: "自动驾驶与机器人中的 SLAM 技术：图中八章课程 38 个原目录条目拆为 60 个知识点，对应原论文、作者教材、官方标准、配套源码与工程文档。"
sources:
  - ../../sources/courses/slam-autonomous-driving-robotics-outline-2026-12-31.md
  - https://www.shenlanxueyuan.com/course/811
  - https://github.com/gaoxiang12/slam_in_autonomous_driving
  - https://arxiv.org/abs/1711.02508
  - https://arxiv.org/abs/1512.02363
updated: 2026-12-31
---

# 自动驾驶与机器人中的 SLAM 技术：八章一手资料索引

**首屏导读**：按用户上传目录，逐项拆解 38 个编号/实践条目中的 60 个可独立检索知识点，对应 75 个去重的一手入口。它是从数学、惯导、多传感器融合、扫描匹配、LIO 到地图工程的学习参考目录，不是付费课程内容转录或一批论文全文读后总结。

## 快速入口

- [同名课程官方页（深蓝学院，讲师高翔）](https://www.shenlanxueyuan.com/course/811) ；已核对公开大纲，图中第八章标题与官网版本不同（官网“离线建图与在线定位系统”），内容范围一致。
- [作者配套教材与开源代码 SAD](https://github.com/gaoxiang12/slam_in_autonomous_driving)；教材共有不同的章节编号，以下直接链接作者仓库实际路径。
- [详尽来源归档与核验口径](../../sources/courses/slam-autonomous-driving-robotics-outline-2026-12-31.md)；没有访问或通读课程视频/讲义，引用论文/教材/参考实现并非课程指定参考书目。

| 章 | 图中原条目 | 分拆知识点 | 知识库关联入口 |
|---|---:|---:|---|
| 1. 自动驾驶概述、基础数学知识回顾 | 4 | 5 | [导航工程流程](../../wiki/methods/robot-navigation-workflow.md) · [导航纵深路线](../../roadmap/depth-navigation.md) |
| 2. 惯性导航与组合导航 | 5 | 8 | [状态估计](../../wiki/concepts/state-estimation.md) · [IMU 原理](../../wiki/concepts/imu-principles-algorithms-camera-sync.md) |
| 3. 预积分原理 | 5 | 6 | [多传感器融合](../../wiki/concepts/sensor-fusion.md) · [状态估计工程流程](../../wiki/methods/robot-state-estimation-workflow.md) |
| 4. 基础点云处理 | 4 | 10 | [LiDAR 感知原理](../../wiki/concepts/lidar-sensing.md) |
| 5. 2D激光SLAM | 6 | 10 | [激光 SLAM 综述](../../wiki/concepts/lidar-slam-survey-2026.md) |
| 6. 3D 激光SLAM | 4 | 6 | [LiDAR 里程计与融合](../../wiki/methods/lidar-odometry-fusion.md) |
| 7. LIO系统 | 6 | 7 | [LiDAR 里程计与融合](../../wiki/methods/lidar-odometry-fusion.md) · [状态估计纵深路线](../../roadmap/depth-state-estimation.md) |
| 8. 点云地图的生成与点云融合定位 | 4 | 8 | [导航工程流程](../../wiki/methods/robot-navigation-workflow.md) · [激光 SLAM 综述](../../wiki/concepts/lidar-slam-survey-2026.md) |
| 合计 | 38 | 60 | — |

## 按章节选读

原目录编号不改；同一条目中多种算法或操作分拆时加 a、b 等后缀；第三章图上未编号的实践单列为 3.实践。每个编号至少提供一个相关的原始论文、作者教材、官方文档或配套代码入口。

### 第 1 章：自动驾驶概述、基础数学知识回顾

区分驾驶自动化等级与定位/建图职责，先补刚体运动和估计数学。

| 编号 | 知识点 | 相关一手资料 | 核对边界 |
|---|---|---|---|
| 1.1 | 课程内容安排 | [原课程官方大纲](https://www.shenlanxueyuan.com/course/811)；[高翔教材（出版社）](https://cbjj.phei.com.cn/module/goods/wssd_content.jsp?bookid=62918)；[高翔 SAD 配套源码](https://github.com/gaoxiang12/slam_in_autonomous_driving) | 已核对原课程公开大纲；视频/课件未获取 |
| 1.2a | 自动驾驶的分类 | [SAE J3016（2026修订）](https://saemobilus.sae.org/standards/j3016_202609-taxonomy-definitions-terms-related-driving-automation-systems-road-motor-vehicles)；[原课程官方大纲](https://www.shenlanxueyuan.com/course/811) | SAE 分级是功能角色定义，不等于安全性排名 |
| 1.2b | 自动驾驶中的定位与地图技术 | [Barfoot 作者教材](https://asrl.utias.utoronto.ca/~tdb/bib/barfoot_ser24.pdf)；[高翔 SAD 配套源码](https://github.com/gaoxiang12/slam_in_autonomous_driving)；[LOAM 原论文](https://www.roboticsproceedings.org/rss10/p07.html) | — |
| 1.3 | 基础数学知识回顾 | [Barfoot 作者教材](https://asrl.utias.utoronto.ca/~tdb/bib/barfoot_ser24.pdf)；[Solà ESKF](https://arxiv.org/abs/1711.02508)；[高翔教材（出版社）](https://cbjj.phei.com.cn/module/goods/wssd_content.jsp?bookid=62918) | 官方页进一步列点、坐标系、李群李代数、旋转、运动学、滤波；作者教材涵盖 |
| 1.4 | 运动学程序案例 | [SAD ch2/motion.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch2/motion.cc)；[原课程官方大纲](https://www.shenlanxueyuan.com/course/811) | 书籍配套代码非课程作业答案 |

### 第 2 章：惯性导航与组合导航

从 IMU 惯性传播与误差协方差开始，再融合 GNSS/RTK 和轮速。

| 编号 | 知识点 | 相关一手资料 | 核对边界 |
|---|---|---|---|
| 2.1 | 章节内容介绍 | [原课程官方大纲](https://www.shenlanxueyuan.com/course/811)；[高翔 SAD 配套源码](https://github.com/gaoxiang12/slam_in_autonomous_driving) | — |
| 2.2a | IMU系统的运动学方程 | [Solà ESKF](https://arxiv.org/abs/1711.02508)；[Barfoot 作者教材](https://asrl.utias.utoronto.ca/~tdb/bib/barfoot_ser24.pdf)；[SAD ch3/imu_integration.h](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch3/imu_integration.h) | — |
| 2.2b | IMU系统的噪声方程 | [Solà ESKF](https://arxiv.org/abs/1711.02508)；[Forster 预积分原论文](https://arxiv.org/abs/1512.02363)；[SAD ch3/imu_integration.h](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch3/imu_integration.h) | — |
| 2.3a | 卫星导航的原理 | [GPS 官方接口规范](https://www.gps.gov/interface-control-documents-icds-interface-specifications-iss)；[RTKLIB](https://github.com/tomojitakasu/RTKLIB) | — |
| 2.3b | 卫星导航的数据结果 | [SAD ch3/process_gnss.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch3/process_gnss.cc)；[RTKLIB](https://github.com/tomojitakasu/RTKLIB)；[原课程官方大纲](https://www.shenlanxueyuan.com/course/811) | 官方大纲中的 RTK 轨迹读取相关入口 |
| 2.4 | 误差卡尔曼滤波器原理 | [Solà ESKF](https://arxiv.org/abs/1711.02508)；[SAD ch3/eskf.hpp](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch3/eskf.hpp) | — |
| 2.5a | ESKF实现组合导航 | [Solà ESKF](https://arxiv.org/abs/1711.02508)；[SAD ch3/run_eskf_gins.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch3/run_eskf_gins.cc)；[SAD ch3/eskf.hpp](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch3/eskf.hpp) | — |
| 2.5b | 轮速融合 | [Barfoot 作者教材](https://asrl.utias.utoronto.ca/~tdb/bib/barfoot_ser24.pdf)；[SAD ch3/run_eskf_gins.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch3/run_eskf_gins.cc)；[SAD ch3/eskf.hpp](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch3/eskf.hpp)；[原课程官方大纲](https://www.shenlanxueyuan.com/course/811) | 作者源码 run_eskf_gins.cc 用 with_odom 开关调用 ObserveWheelSpeed，eskf.hpp 实现轮速观测更新 |

### 第 3 章：预积分原理

把高频 IMU 读数压缩为关键帧间相对量，并通过图优化处理偏置和噪声。

| 编号 | 知识点 | 相关一手资料 | 核对边界 |
|---|---|---|---|
| 3.1 | 章节内容介绍 | [原课程官方大纲](https://www.shenlanxueyuan.com/course/811)；[高翔教材（出版社）](https://cbjj.phei.com.cn/module/goods/wssd_content.jsp?bookid=62918) | — |
| 3.2 | IMU状态的预积分模型 | [Forster 预积分原论文](https://arxiv.org/abs/1512.02363)；[SAD ch4/imu_preintegration.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch4/imu_preintegration.cc) | — |
| 3.3 | 预积分的噪声模型 | [Forster 预积分原论文](https://arxiv.org/abs/1512.02363)；[SAD ch4/imu_preintegration.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch4/imu_preintegration.cc)；[Barfoot 作者教材](https://asrl.utias.utoronto.ca/~tdb/bib/barfoot_ser24.pdf) | — |
| 3.4a | 图优化 | [Grisetti 图SLAM教程](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/grisetti10titsmag.pdf)；[g2o](https://github.com/RainerKuemmerle/g2o)；[GTSAM](https://gtsam.org/)；[SAD ch4/g2o_types.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch4/g2o_types.cc) | — |
| 3.4b | 雅可比 | [Barfoot 作者教材](https://asrl.utias.utoronto.ca/~tdb/bib/barfoot_ser24.pdf)；[Forster 预积分原论文](https://arxiv.org/abs/1512.02363)；[SAD ch4/g2o_types.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch4/g2o_types.cc) | — |
| 3.实践 | 基于预积分系统的组合导航 | [Forster 预积分原论文](https://arxiv.org/abs/1512.02363)；[SAD ch4/run_gins_pre_integ.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch4/run_gins_pre_integ.cc)；[原课程官方大纲](https://www.shenlanxueyuan.com/course/811) | — |

### 第 4 章：基础点云处理

从测距转点云，理解暴力最近邻、空间栅格/体素、树索引及几何拟合。

| 编号 | 知识点 | 相关一手资料 | 核对边界 |
|---|---|---|---|
| 4.1 | 激光传感器的数学模型 | [Ouster 测距到坐标公式](https://docs.ouster.com/sensor-docs/firmware/coordinate-system)；[Barfoot 作者教材](https://asrl.utias.utoronto.ca/~tdb/bib/barfoot_ser24.pdf)；[SAD ch5/scan_to_range_image.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch5/scan_to_range_image.cc) | — |
| 4.2 | 点云最近邻方法 | [PCL 官方 API](https://pointclouds.org/documentation/)；[SAD ch5/test_nn.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch5/test_nn.cc) | — |
| 4.3a | KNN数据结构的实现：暴力方法 | [SAD ch5/bfnn.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch5/bfnn.cc)；[SAD ch5/test_nn.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch5/test_nn.cc) | — |
| 4.3b | 栅格方法 | [SAD ch5/gridnn.hpp](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch5/gridnn.hpp)；[SAD ch5/test_nn.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch5/test_nn.cc) | — |
| 4.3c | 体素方法 | [SAD ch5/gridnn.hpp](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch5/gridnn.hpp)；[Downsampling a PointCloud using a VoxelGrid filter](https://pointclouds.org/documentation/tutorials/voxel_grid.html)；[SAD ch5/test_nn.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch5/test_nn.cc) | — |
| 4.3d | K-d树 | [Bentley K-d树原论文](https://tildesites.bowdoin.edu/~ltoma/teaching/cs340/spring05/coursestuff/kdtree-bentley.pdf)；[SAD ch5/kdtree.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch5/kdtree.cc)；[SAD ch5/test_nn.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch5/test_nn.cc) | — |
| 4.3e | 八叉树 | [Octree-based spatial partitioning and search](https://pointclouds.org/documentation/tutorials/octree.html)；[SAD ch5/octo_tree.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch5/octo_tree.cc)；[SAD ch5/test_nn.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch5/test_nn.cc) | — |
| 4.3f | 各类方法的对比讨论 | [SAD ch5/test_nn.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch5/test_nn.cc)；[原课程官方大纲](https://www.shenlanxueyuan.com/course/811) | 作者测试程序提供对照入口，不直接声称所有方法排名 |
| 4.4a | 数据拟合问题：直线拟合 | [SAD ch5/linear_fitting.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch5/linear_fitting.cc)；[RANSAC model fitting](https://pointclouds.org/documentation/tutorials/random_sample_consensus.html)；[Barfoot 作者教材](https://asrl.utias.utoronto.ca/~tdb/bib/barfoot_ser24.pdf) | — |
| 4.4b | 平面拟合问题的实现方式 | [SAD ch5/linear_fitting.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch5/linear_fitting.cc)；[RANSAC model fitting](https://pointclouds.org/documentation/tutorials/random_sample_consensus.html) | — |

### 第 5 章：2D激光SLAM

建立扫描匹配—占据栅格—局部子图—回环与位姿图的完整认识。

| 编号 | 知识点 | 相关一手资料 | 核对边界 |
|---|---|---|---|
| 5.1 | 章节内容介绍 | [原课程官方大纲](https://www.shenlanxueyuan.com/course/811)；[高翔教材（出版社）](https://cbjj.phei.com.cn/module/goods/wssd_content.jsp?bookid=62918) | — |
| 5.2 | 2D激光SLAM的基本框架 | [Cartographer 原论文](https://research.google/pubs/real-time-loop-closure-in-2d-lidar-slam/)；[Cartographer 官方算法文档](https://google-cartographer-ros.readthedocs.io/en/latest/algo_walkthrough.html)；[SAD ch6/test_2d_mapping.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch6/test_2d_mapping.cc) | — |
| 5.3a | Scan Matching的ICP | [Besl & McKay ICP](https://graphics.stanford.edu/~smr/ICP/comparison/besl-mckay-icp-pami92.pdf)；[SAD ch6/icp_2d.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch6/icp_2d.cc) | — |
| 5.3b | Scan Matching的ICL | [Alshawa ICL 原论文](https://hrcak.srce.hr/clanak/32563)；[Censi 点线ICP](https://authors.library.caltech.edu/records/vcxzb-61e65)；[SAD ch6/icp_2d.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch6/icp_2d.cc) | 图及课程大纲均为ICL；Alshawa 原ICL是3D线特征配准，讲师源代码有2D点到拟合线距离；未确认讲师所指原论文，不把ICL改成PLICP |
| 5.3c | Scan Matching的高斯场算法 | [SAD ch6/likelihood_field.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch6/likelihood_field.cc)；[Olson CSM 原论文](https://april.eecs.umich.edu/papers/details.php?name=olson2009icra)；[Probabilistic Robotics 作者教材](https://robots.stanford.edu/probabilistic-robotics/) | 相关高斯/似然场匹配入口；课程原代码为 LikelihoodField 栅格距离场，未声称等同 NDT 或 3D Gaussian Splatting |
| 5.4a | 占据栅格地图的生成 | [Elfes 占据栅格原文](https://arxiv.org/abs/1304.1098)；[SAD ch6/occupancy_map.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch6/occupancy_map.cc) | — |
| 5.4b | 占据栅格地图的更新 | [Elfes 占据栅格原文](https://arxiv.org/abs/1304.1098)；[SAD ch6/occupancy_map.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch6/occupancy_map.cc)；[Cartographer 官方算法文档](https://google-cartographer-ros.readthedocs.io/en/latest/algo_walkthrough.html) | — |
| 5.5 | 子地图的管理 | [Cartographer 原论文](https://research.google/pubs/real-time-loop-closure-in-2d-lidar-slam/)；[Cartographer 官方算法文档](https://google-cartographer-ros.readthedocs.io/en/latest/algo_walkthrough.html)；[SAD ch6/submap.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch6/submap.cc) | — |
| 5.6a | 回环检测 | [Cartographer 原论文](https://research.google/pubs/real-time-loop-closure-in-2d-lidar-slam/)；[SAD ch6/loop_closing.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch6/loop_closing.cc) | — |
| 5.6b | 2D位姿图 | [Grisetti 图SLAM教程](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/grisetti10titsmag.pdf)；[g2o](https://github.com/RainerKuemmerle/g2o)；[SAD ch6/loop_closing.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch6/loop_closing.cc) | — |

### 第 6 章：3D 激光SLAM

对比点到点/面配准、分布配准与特征式里程计，再理解松耦合融合。

| 编号 | 知识点 | 相关一手资料 | 核对边界 |
|---|---|---|---|
| 6.1a | 多线激光的Scan Matching：ICP | [Besl & McKay ICP](https://graphics.stanford.edu/~smr/ICP/comparison/besl-mckay-icp-pami92.pdf)；[SAD ch7/icp_3d.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch7/icp_3d.cc)；[KISS-ICP 原论文](https://arxiv.org/abs/2209.15397) | — |
| 6.1b | 多线激光的Scan Matching：NDT | [Biber NDT 原论文](https://doi.org/10.1109/IROS.2003.1249285)；[Magnusson 3D NDT 原文](https://portal.fis.tum.de/en/publications/scan-registration-for-autonomous-mining-vehicles-using-3d-ndt/)；[PCL 3D NDT 教程](https://pointclouds.org/documentation/tutorials/normal_distributions_transform.html)；[SAD ch7/ndt_3d.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch7/ndt_3d.cc) | — |
| 6.2a | 直接法LO | [SAD ch7/direct_ndt_lo.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch7/direct_ndt_lo.cc)；[KISS-ICP 原论文](https://arxiv.org/abs/2209.15397) | — |
| 6.2b | 特征法LO | [LOAM 原论文](https://www.roboticsproceedings.org/rss10/p07.html)；[SAD ch7/loam-like](https://github.com/gaoxiang12/slam_in_autonomous_driving/tree/master/src/ch7/loam-like) | — |
| 6.3 | 松耦合LIO | [SAD ch7/loosely_coupled_lio/loosely_lio.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch7/loosely_coupled_lio/loosely_lio.cc)；[原课程官方大纲](https://www.shenlanxueyuan.com/course/811)；[Barfoot 作者教材](https://asrl.utias.utoronto.ca/~tdb/bib/barfoot_ser24.pdf) | 作者代码将激光里程计位姿作为滤波观测；区别于原始点直接入滤波或因子图 |
| 6.4 | 作业实践 | [原课程官方大纲](https://www.shenlanxueyuan.com/course/811)；[高翔 SAD 配套源码](https://github.com/gaoxiang12/slam_in_autonomous_driving)；[SAD ch7/loam-like](https://github.com/gaoxiang12/slam_in_autonomous_driving/tree/master/src/ch7/loam-like) | 公开工程代码供复现，不提供付费作业答案 |

### 第 7 章：LIO系统

区别迭代滤波、误差状态和预积分因子，把 LiDAR 与 IMU 紧耦合。

| 编号 | 知识点 | 相关一手资料 | 核对边界 |
|---|---|---|---|
| 7.1 | 本章内容介绍 | [原课程官方大纲](https://www.shenlanxueyuan.com/course/811)；[高翔教材（出版社）](https://cbjj.phei.com.cn/module/goods/wssd_content.jsp?bookid=62918) | — |
| 7.2a | 紧耦合LIO系统：基于IEKF的实现 | [FAST-LIO2 原论文](https://arxiv.org/abs/2107.06829)；[FAST-LIO 作者源码](https://github.com/hku-mars/FAST_LIO)；[SAD ch8/lio-iekf/lio_iekf.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch8/lio-iekf/lio_iekf.cc)；[SAD ch8/lio-iekf/iekf.hpp](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch8/lio-iekf/iekf.hpp) | — |
| 7.2b | IEKF与ESKF的不同点 | [Bell & Cathey 迭代 KF 原论文](https://ieeexplore.ieee.org/document/250476/)；[Barfoot 作者教材](https://asrl.utias.utoronto.ca/~tdb/bib/barfoot_ser24.pdf)；[Solà ESKF](https://arxiv.org/abs/1711.02508)；[SAD ch8/lio-iekf/iekf.hpp](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch8/lio-iekf/iekf.hpp)；[SAD ch3/eskf.hpp](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch3/eskf.hpp) | 课程这里IEKF指迭代扩展卡尔曼滤波（iterated EKF），不能无条件等同 Invariant EKF；作者实现类 IESKF，用 num_iterations_ 重复观测更新；误差状态与迭代更新并非互斥 |
| 7.3 | 紧耦合LIO系统：基于预积分的实现 | [Forster 预积分原论文](https://arxiv.org/abs/1512.02363)；[LIO-SAM 原论文](https://arxiv.org/abs/2007.00258)；[LIO-SAM 作者代码](https://github.com/TixiaoShan/LIO-SAM)；[SAD ch8/lio-preinteg/lio_preinteg.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch8/lio-preinteg/lio_preinteg.cc) | — |
| 7.4 | LIO系统用于建图前端 | [LIO-SAM 原论文](https://arxiv.org/abs/2007.00258)；[FAST-LIO2 原论文](https://arxiv.org/abs/2107.06829)；[SAD ch9/frontend.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch9/frontend.cc) | — |
| 7.5 | 代码实践 | [SAD ch8/test](https://github.com/gaoxiang12/slam_in_autonomous_driving/tree/master/src/ch8/test)；[SAD ch8/lio-iekf/lio_iekf.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch8/lio-iekf/lio_iekf.cc)；[SAD ch8/lio-preinteg/lio_preinteg.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch8/lio-preinteg/lio_preinteg.cc) | — |
| 7.6 | 作业实践 | [原课程官方大纲](https://www.shenlanxueyuan.com/course/811)；[高翔 SAD 配套源码](https://github.com/gaoxiang12/slam_in_autonomous_driving)；[FAST-LIO 作者源码](https://github.com/hku-mars/FAST_LIO) | 相关公开代码练习，非课程作业答案 |

### 第 8 章：点云地图的生成与点云融合定位

离线前后端生成地图，切分并按需加载，再利用惯性预测与扫描匹配更新实现定位。

| 编号 | 知识点 | 相关一手资料 | 核对边界 |
|---|---|---|---|
| 8.1 | 点云建图的流程 | [LOAM 原论文](https://www.roboticsproceedings.org/rss10/p07.html)；[LIO-SAM 原论文](https://arxiv.org/abs/2007.00258)；[SAD ch9/frontend.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch9/frontend.cc)；[SAD ch9/optimization.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch9/optimization.cc) | — |
| 8.2a | 前端、后端的分离 | [SAD ch9/frontend.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch9/frontend.cc)；[SAD ch9/optimization.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch9/optimization.cc)；[Grisetti 图SLAM教程](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/grisetti10titsmag.pdf) | — |
| 8.2b | 回环检测 | [SAD ch9/loopclosure.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch9/loopclosure.cc)；[Scan Context 原作者论文页](https://gisbi-kim.github.io/publication/kim2018scan/)；[LIO-SAM 原论文](https://arxiv.org/abs/2007.00258) | — |
| 8.2c | 位姿图 | [Grisetti 图SLAM教程](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/grisetti10titsmag.pdf)；[g2o](https://github.com/RainerKuemmerle/g2o)；[SAD ch9/optimization.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch9/optimization.cc) | — |
| 8.3a | 地图的切片 | [SAD ch9/split_map.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch9/split_map.cc) | — |
| 8.3b | 地图的导出 | [SAD ch9/dump_map.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch9/dump_map.cc)；[SAD ch9/split_map.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch9/split_map.cc)；[PCD 格式规范](https://pointclouds.org/documentation/tutorials/pcd_file_format.html) | — |
| 8.3c | 地图的加载 | [SAD ch10/fusion.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch10/fusion.cc)；[PCD 格式规范](https://pointclouds.org/documentation/tutorials/pcd_file_format.html) | 源码 LoadMapIndex/LoadMap 按位姿选取 PCD 切片 |
| 8.4 | 基于ESKF的实时定位实现 | [SAD ch10/fusion.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch10/fusion.cc)；[SAD ch10/run_fusion_offline.cc](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch10/run_fusion_offline.cc)；[SAD ch3/eskf.hpp](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch3/eskf.hpp)；[Solà ESKF](https://arxiv.org/abs/1711.02508) | 配套示例离线回放入口；在线算法思想和真机部署性能不等同 |

## 容易混淆的原图术语

- **ICL**：原图和官方课程大纲均使用该拼写。Alshawa 的原始 ICL 论文确为线特征配准，但处理的是三维 TLS 点云；作者教材代码 `Icp2d::AlignGaussNewtonPoint2Plane` 实际对二维点到拟合线距离进行优化。将原论文与二维 PLICP 原文并列用于理解，不推断讲师一定引用其中哪篇，也不擅自把 ICL 改写为 ICP。
- **高斯场**：此处是 2D 扫描匹配与似然场相关知识，作者仓库的 `LikelihoodField` 生成栅格残差场并优化；NDT 是局部分布配准，3D Gaussian Splatting 是另外的表达/渲染路线。没有讲义时不认定课程术语等于其他方法。
- **IEKF / ESKF**：这里 IEKF 指迭代更新扩展卡尔曼滤波，而 ESKF 是误差状态表示。二者可以同时出现，高翔代码 `IESKF` 采用重复更新；不要与 Invariant EKF 仅凭缩写合并。
- **松耦合 / 紧耦合 LIO**：前者可使用独立激光里程计位姿作滤波观测；后者在联合估计中使用点云残差或预积分等约束。FAST-LIO2 与 LIO-SAM 分别是滤波式与因子图式代表，不把两者描述成同一实现。
- **地图切片、导出、加载**：作者第9章 `split_map.cc` 和 `dump_map.cc` 对应地图生成，后续 `fusion.cc` 中 `LoadMapIndex` / `LoadMap` 按位姿加载 PCD 文件；地图配准后由 ESKF 观测更新。公开源码给出离线回放入口，未实际编译运行或在机器人上测试。

## 参考来源

- [课程大纲、逐个入口核验与限制](../../sources/courses/slam-autonomous-driving-robotics-outline-2026-12-31.md)
- [高翔 SAD 官方仓库](https://github.com/gaoxiang12/slam_in_autonomous_driving)
- [原课程公开大纲](https://www.shenlanxueyuan.com/course/811)

