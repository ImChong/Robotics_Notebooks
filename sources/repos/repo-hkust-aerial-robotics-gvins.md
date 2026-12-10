# HKUST-Aerial-Robotics/GVINS：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/HKUST-Aerial-Robotics/GVINS
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓库主页与 `d2cf40b49c6eb0e6ad3caa4f613713983be3fd74` 提交下的 `README.md`、`camera_model/package.xml`、`estimator/package.xml`、`feature_tracker/package.xml`、`docker/run.sh`、`estimator/launch/visensor_f9p.launch`、`feature_tracker/src/feature_tracker_node.cpp`、`estimator/src/estimator.h`、`estimator/src/estimator.cpp` 与 `estimator/src/estimator_node.cpp`。
- **通读：** 已完成
- **核对的提交：** `d2cf40b49c6eb0e6ad3caa4f613713983be3fd74`
- **README：** https://github.com/HKUST-Aerial-Robotics/GVINS/blob/d2cf40b49c6eb0e6ad3caa4f613713983be3fd74/README.md
- **维护方短描述：** Tightly coupled GNSS-Visual-Inertial system for locally smooth and globally consistent state estimation in complex environment.
- **文档段落：** Prerequisites、Build GVINS、Docker Support、Run GVINS with our dataset、Run GVINS with your device
- **核对结论：** 该仓库（GPL-3.0 许可）是基于非线性优化的紧耦合 GNSS-视觉-惯性状态估计系统（适配自 VINS-Mono，面向 ROS 1 Kinetic / `catkin` 环境，依赖 Eigen 3.3.3、Ceres 1.12.0 与 `gnss_comm`）。系统包含 `gvins_camera_model`、`gvins_feature_tracker` 与 `gvins` 三个功能包；启动 `visensor_f9p.launch` 后，前端节点跟踪图像特征并发布 `/gvins_feature_tracker/feature`，后端 `estimator_node` 在独立 `process()` 线程中完成 IMU、视觉特征与多星座 GNSS 伪距/多普勒/星历测量对齐，并在 `Estimator` 中联合优化 ECEF 坐标与局部 ENU 对齐位姿。`camera_model/package.xml` 与 `feature_tracker/package.xml` 内的 `<license>` 字段尚保留 `TODO`，根目录 `LICENCE` 与 `estimator/package.xml` 声明 GPLv3。
- [README.md](https://github.com/HKUST-Aerial-Robotics/GVINS/blob/d2cf40b49c6eb0e6ad3caa4f613713983be3fd74/README.md)
- [estimator/launch/visensor_f9p.launch](https://github.com/HKUST-Aerial-Robotics/GVINS/blob/d2cf40b49c6eb0e6ad3caa4f613713983be3fd74/estimator/launch/visensor_f9p.launch)
- [estimator/src/estimator_node.cpp](https://github.com/HKUST-Aerial-Robotics/GVINS/blob/d2cf40b49c6eb0e6ad3caa4f613713983be3fd74/estimator/src/estimator_node.cpp)
- [feature_tracker/src/feature_tracker_node.cpp](https://github.com/HKUST-Aerial-Robotics/GVINS/blob/d2cf40b49c6eb0e6ad3caa4f613713983be3fd74/feature_tracker/src/feature_tracker_node.cpp)
