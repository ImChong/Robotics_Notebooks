# 自动驾驶与机器人中的 SLAM 技术：课程来源及一手文献归档

- **资料类型：** course（用户提供的八章目录图）
- **图中出处：** 2026-12-31 用户上传；原图水印“公众号：智驾机器人技术前线”，并未据此认定发布者或授课者。经题名和章节逐项核对找到深蓝学院同名[课程官方页](https://www.shenlanxueyuan.com/course/811)，讲师高翔；图第八章与官网标题不同，课程大纲主题一致。
- **核对范围：** 查看图片和公开课程大纲，核对高翔同名教材作者配套仓库 README 与对应文件/目录，关键源码核验包括 KNN 测试、二维 ICP 点线距离、LikelihoodField、轮速观测、迭代误差状态滤波和地图切片加载；核对独立原论文/教材/标准/官方工程文档的身份与入口。未获取付费课程课件和完整视频，未逐篇全文通读或运行所有引用项目。
- **通读：** 未完成
- **收录日期：** 2026-12-31
- **索引：** [八章知识点对照](../../references/papers/slam-autonomous-driving-robotics-course-primary-reading.md)

## 逐章覆盖率核对

| 原图章节 | 原条目 | 分拆知识点 | 至少一处相关一手入口 |
|---|---:|---:|---:|
| 1. 自动驾驶概述、基础数学知识回顾 | 4 | 5 | 5 |
| 2. 惯性导航与组合导航 | 5 | 8 | 8 |
| 3. 预积分原理 | 5 | 6 | 6 |
| 4. 基础点云处理 | 4 | 10 | 10 |
| 5. 2D激光SLAM | 6 | 10 | 10 |
| 6. 3D 激光SLAM | 4 | 6 | 6 |
| 7. LIO系统 | 6 | 7 | 7 |
| 8. 点云地图的生成与点云融合定位 | 4 | 8 | 8 |
| 合计 | 38 | 60 | 60 |

第 1 章图 1.4 写运动学程序案例，官方大纲把运动学实践列在数学回顾内；第 3 章的无编号实践归为 3.实践；第 8 章标题按图保留。原图每一个条目均出现在索引中；复合条目拆分不等于新增课程章节。

## 一手资料索引

75 个链接按首次出现顺序去重，其中既包括原论文/标准/教材，也包括作者仓库内不同文件入口（不能称为 75 篇论文）。

| ID | 资料 / 文件 | 作者或发布者 | 入口 | 核对范围 |
|---|---|---|---|---|
| COURSE | 自动驾驶与机器人中的SLAM技术 | 深蓝学院（高翔） | [查看](https://www.shenlanxueyuan.com/course/811) | 官方公开课程大纲，核对章节和实践主题 |
| BOOK | 自动驾驶与机器人中的SLAM技术：从理论到实践 | 高翔；电子工业出版社 | [查看](https://cbjj.phei.com.cn/module/goods/wssd_content.jsp?bookid=62918) | 出版社书目和简介经公开搜索核对，直接访问暂时503；另有作者仓库可核对 |
| SAD | SLAM in Autonomous Driving Book (SAD Book) | 高翔 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving) | 作者配套源码，十章书籍代码对应八章课程知识点而非同编号 |
| SAE | SAE J3016_202609 driving automation taxonomy | SAE International | [查看](https://saemobilus.sae.org/standards/j3016_202609-taxonomy-definitions-terms-related-driving-automation-systems-road-motor-vehicles) | 标准正式目录 |
| BAR | State Estimation for Robotics, 2nd edition | Timothy D. Barfoot | [查看](https://asrl.utias.utoronto.ca/~tdb/bib/barfoot_ser24.pdf) | 作者教材PDF |
| LOAM | LOAM: Lidar Odometry and Mapping in Real-time | Zhang & Singh | [查看](https://www.roboticsproceedings.org/rss10/p07.html) | 原论文 |
| SOLA | Quaternion kinematics for the error-state Kalman filter | Joan Solà | [查看](https://arxiv.org/abs/1711.02508) | 原始技术论述 |
| MOTION | SAD / src/ch2/motion.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch2/motion.cc) | 作者仓库实际存在的路径 |
| IMU | SAD / src/ch3/imu_integration.h | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch3/imu_integration.h) | 作者仓库实际存在的路径 |
| PRE | On-Manifold Preintegration for Real-Time Visual-Inertial Odometry | Forster et al. | [查看](https://arxiv.org/abs/1512.02363) | 原论文 |
| GPS | Interface Control Documents & Interface Specifications | GPS.gov | [查看](https://www.gps.gov/interface-control-documents-icds-interface-specifications-iss) | 官方接口规范 |
| RTK | RTKLIB | Tomoji Takasu / RTKLIB | [查看](https://github.com/tomojitakasu/RTKLIB) | 作者 GNSS/RTK 开源程序 |
| GNSS | SAD / src/ch3/process_gnss.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch3/process_gnss.cc) | 作者仓库实际存在的路径 |
| ESKF | SAD / src/ch3/eskf.hpp | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch3/eskf.hpp) | 作者仓库实际存在的路径 |
| GINS | SAD / src/ch3/run_eskf_gins.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch3/run_eskf_gins.cc) | 作者仓库实际存在的路径 |
| PREC | SAD / src/ch4/imu_preintegration.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch4/imu_preintegration.cc) | 作者仓库实际存在的路径 |
| GPOSE | A Tutorial on Graph-Based SLAM | Grisetti et al. | [查看](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/grisetti10titsmag.pdf) | 作者教程 |
| G2O | g2o: A General Framework for Graph Optimization | Kümmerle et al. | [查看](https://github.com/RainerKuemmerle/g2o) | 作者官方优化器 |
| GTSAM | GTSAM | Dellaert et al. | [查看](https://gtsam.org/) | 官方因子图工具 |
| JAC | SAD / src/ch4/g2o_types.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch4/g2o_types.cc) | 作者仓库实际存在的路径 |
| GINSP | SAD / src/ch4/run_gins_pre_integ.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch4/run_gins_pre_integ.cc) | 作者仓库实际存在的路径 |
| LIDAR | Ouster Sensor Docs | Ouster | [查看](https://docs.ouster.com/sensor-docs/firmware/coordinate-system) | 传感器官方文档 |
| LASER | SAD / src/ch5/scan_to_range_image.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch5/scan_to_range_image.cc) | 作者仓库实际存在的路径 |
| PCL | Point Cloud Library | PCL maintainers | [查看](https://pointclouds.org/documentation/) | 官方 API |
| NNTEST | SAD / src/ch5/test_nn.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch5/test_nn.cc) | 作者仓库实际存在的路径 |
| BF | SAD / src/ch5/bfnn.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch5/bfnn.cc) | 作者仓库实际存在的路径 |
| GRID | SAD / src/ch5/gridnn.hpp | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch5/gridnn.hpp) | 作者仓库实际存在的路径 |
| VOX | Downsampling a PointCloud using a VoxelGrid filter | PCL maintainers | [查看](https://pointclouds.org/documentation/tutorials/voxel_grid.html) | 官方教程 |
| KDT | Multidimensional binary search trees used for associative searching | Jon Louis Bentley | [查看](https://tildesites.bowdoin.edu/~ltoma/teaching/cs340/spring05/coursestuff/kdtree-bentley.pdf) | 高校课程公开原论文PDF（DOI 10.1145/361002.361007） |
| KD | SAD / src/ch5/kdtree.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch5/kdtree.cc) | 作者仓库实际存在的路径 |
| OCT | Octree-based spatial partitioning and search | PCL maintainers | [查看](https://pointclouds.org/documentation/tutorials/octree.html) | 官方教程 |
| OCTC | SAD / src/ch5/octo_tree.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch5/octo_tree.cc) | 作者仓库实际存在的路径 |
| FITT | SAD / src/ch5/linear_fitting.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch5/linear_fitting.cc) | 作者仓库实际存在的路径 |
| FIT | RANSAC model fitting | PCL maintainers | [查看](https://pointclouds.org/documentation/tutorials/random_sample_consensus.html) | 官方教程，鲁棒拟合补充 |
| CART | Real-Time Loop Closure in 2D LIDAR SLAM | Hess et al. | [查看](https://research.google/pubs/real-time-loop-closure-in-2d-lidar-slam/) | Cartographer 原论文 |
| CARTDOC | Cartographer Algorithm Walkthrough | Cartographer maintainers | [查看](https://google-cartographer-ros.readthedocs.io/en/latest/algo_walkthrough.html) | 官方框架说明 |
| MAP2 | SAD / src/ch6/test_2d_mapping.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch6/test_2d_mapping.cc) | 作者仓库实际存在的路径 |
| ICP | A Method for Registration of 3-D Shapes | Besl & McKay | [查看](https://graphics.stanford.edu/~smr/ICP/comparison/besl-mckay-icp-pami92.pdf) | 原论文 PDF |
| ICP2 | SAD / src/ch6/icp_2d.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch6/icp_2d.cc) | 作者仓库实际存在的路径 |
| ICL | ICL: Iterative closest line — A novel point cloud registration algorithm based on linear features | M. Alshawa | [查看](https://hrcak.srce.hr/clanak/32563) | 原论文；3D线特征，不认定课程精确指此论文 |
| PLICP | An ICP variant using a point-to-line metric | Andrea Censi | [查看](https://authors.library.caltech.edu/records/vcxzb-61e65) | 原作者机构档案 |
| FIELD | SAD / src/ch6/likelihood_field.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch6/likelihood_field.cc) | 作者仓库实际存在的路径 |
| CSM | Real-Time Correlative Scan Matching | Edwin Olson | [查看](https://april.eecs.umich.edu/papers/details.php?name=olson2009icra) | 作者项目组论文 |
| PROB | Probabilistic Robotics | Thrun, Burgard & Fox | [查看](https://robots.stanford.edu/probabilistic-robotics/) | 作者教材，似然场章节与定位地图基础 |
| OCC | Occupancy Grids: A Stochastic Spatial Representation for Active Robot Perception | Alberto Elfes | [查看](https://arxiv.org/abs/1304.1098) | 作者原论文公开版；占据栅格 |
| OCCCODE | SAD / src/ch6/occupancy_map.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch6/occupancy_map.cc) | 作者仓库实际存在的路径 |
| SUBMAP | SAD / src/ch6/submap.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch6/submap.cc) | 作者仓库实际存在的路径 |
| LOOP2 | SAD / src/ch6/loop_closing.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch6/loop_closing.cc) | 作者仓库实际存在的路径 |
| ICP3 | SAD / src/ch7/icp_3d.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch7/icp_3d.cc) | 作者仓库实际存在的路径 |
| KISS | KISS-ICP: In Defense of Point-to-Point ICP — Simple, Accurate, and Robust Registration If Done the Right Way | Vizzo et al. | [查看](https://arxiv.org/abs/2209.15397) | 原论文 |
| NDT | The normal distributions transform: a new approach to laser scan matching | Biber & Straßer | [查看](https://doi.org/10.1109/IROS.2003.1249285) | 原论文，最初2D形式 |
| NDTP | Scan registration for autonomous mining vehicles using 3D-NDT | Magnusson, Lilienthal & Duckett | [查看](https://portal.fis.tum.de/en/publications/scan-registration-for-autonomous-mining-vehicles-using-3d-ndt/) | 作者机构原论文记录 |
| NDT3D | Normal Distributions Transform (NDT) 3D registration | PCL maintainers | [查看](https://pointclouds.org/documentation/tutorials/normal_distributions_transform.html) | 官方 3D NDT 实现教程 |
| NDT3 | SAD / src/ch7/ndt_3d.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch7/ndt_3d.cc) | 作者仓库实际存在的路径 |
| DLO | SAD / src/ch7/direct_ndt_lo.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch7/direct_ndt_lo.cc) | 作者仓库实际存在的路径 |
| LOAMLIKE | SAD / src/ch7/loam-like | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/tree/master/src/ch7/loam-like) | 作者仓库实际存在的路径 |
| LOOSE | SAD / src/ch7/loosely_coupled_lio/loosely_lio.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch7/loosely_coupled_lio/loosely_lio.cc) | 作者仓库实际存在的路径 |
| FAST | FAST-LIO2: Fast Direct LiDAR-inertial Odometry | Xu et al. | [查看](https://arxiv.org/abs/2107.06829) | 紧耦合迭代滤波原论文 |
| FASTCODE | FAST_LIO | HKU MARS Lab | [查看](https://github.com/hku-mars/FAST_LIO) | 作者源码 |
| IEKFLIO | SAD / src/ch8/lio-iekf/lio_iekf.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch8/lio-iekf/lio_iekf.cc) | 作者仓库实际存在的路径 |
| IEKF | SAD / src/ch8/lio-iekf/iekf.hpp | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch8/lio-iekf/iekf.hpp) | 作者仓库实际存在的路径 |
| IKF | The iterated Kalman filter update as a Gauss-Newton method | Bell & Cathey | [查看](https://ieeexplore.ieee.org/document/250476/) | 原论文出版者记录 |
| LIOSAM | LIO-SAM: Tightly-coupled Lidar Inertial Odometry via Smoothing and Mapping | Shan et al. | [查看](https://arxiv.org/abs/2007.00258) | 紧耦合图优化原论文 |
| LIOCODE | LIO-SAM official implementation | Tixiao Shan et al. | [查看](https://github.com/TixiaoShan/LIO-SAM) | 作者源码 |
| PLIO | SAD / src/ch8/lio-preinteg/lio_preinteg.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch8/lio-preinteg/lio_preinteg.cc) | 作者仓库实际存在的路径 |
| FRONT | SAD / src/ch9/frontend.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch9/frontend.cc) | 作者仓库实际存在的路径 |
| LIOPRACT | SAD / src/ch8/test | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/tree/master/src/ch8/test) | 作者仓库实际存在的路径 |
| BEND | SAD / src/ch9/optimization.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch9/optimization.cc) | 作者仓库实际存在的路径 |
| LOOP3 | SAD / src/ch9/loopclosure.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch9/loopclosure.cc) | 作者仓库实际存在的路径 |
| SCAN | Scan Context: Egocentric Spatial Descriptor for Place Recognition Within 3D Point Cloud Map | Kim & Kim | [查看](https://gisbi-kim.github.io/publication/kim2018scan/) | 第一作者论文页面 |
| SPLIT | SAD / src/ch9/split_map.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch9/split_map.cc) | 作者仓库实际存在的路径 |
| DUMP | SAD / src/ch9/dump_map.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch9/dump_map.cc) | 作者仓库实际存在的路径 |
| PCD | PCD file format | PCL maintainers | [查看](https://pointclouds.org/documentation/tutorials/pcd_file_format.html) | 官方格式文档 |
| FUSION | SAD / src/ch10/fusion.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch10/fusion.cc) | 作者仓库实际存在的路径 |
| RUNF | SAD / src/ch10/run_fusion_offline.cc | 高翔配套源码 | [查看](https://github.com/gaoxiang12/slam_in_autonomous_driving/blob/master/src/ch10/run_fusion_offline.cc) | 作者仓库实际存在的路径 |

## 核验与未决项

- 公开原课程大纲已经找到，付费课程讲义、完整视频和作业答案尚未访问，因此课程原文通读未完成。出版社旧链接部分请求返回 503，使用公开书目索引核对题名和作者，并保留可靠作者仓库；早期 DOI 出版页面可能限制全文下载，使用作者机构或出版者摘要确认身份。
- 实践题只引用公开作者仓库和相关官方工具，不声称这些就是课程发放代码或作业答案。未做安装、编译或真机复现。
- ICL、高斯场的课程讲义精确理论来源待核实；已给相关独立原论文及作者配套代码，保留原术语。
- 作者仓库中 2D Icp2d、LikelihoodField、ESKF ObserveWheelSpeed、IESKF 迭代更新、split_map 和 Fusion::LoadMap/LoadMapIndex 已查看关键实现片段，不代表完整源码通读。

