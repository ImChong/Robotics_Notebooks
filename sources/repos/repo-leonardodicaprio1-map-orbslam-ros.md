# LeonardoDiCaprio1/Map_ORBSLAM_ROS：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/LeonardoDiCaprio1/Map_ORBSLAM_ROS
- **入库日期：** 2026-12-10
- **核对范围：** `README.md`、`LICENSE`、`CMakeLists.txt`、`package.xml`、`build.sh`、`run_momo.sh`、`run_rgbd_mapping.sh`、`Examples/ROS/ros_rgbd_mapping.cc`、`evaluation/evaluate_ate_scale.py`（提交 `fbafe0414a564505fa0d37a659e2e65eee10eede`）。
- **通读：** 已完成
- **核对的提交：** `fbafe0414a564505fa0d37a659e2e65eee10eede`
- **README：** https://github.com/LeonardoDiCaprio1/Map_ORBSLAM_ROS/blob/fbafe0414a564505fa0d37a659e2e65eee10eede/README.md
- **维护方短描述：** You can densely map datasets through RVIZ and create your own TUM dataset to create maps
- **文档段落：** 环境与依赖（Ubuntu 20.04 / ROS Noetic / PCL 1.13 / Pangolin 0.6）、TUM 数据集制作、稠密建图与 RViz 集成、相机标定脚本
- **核对结论：** 该仓库是在 ORB-SLAM3 基础上魔改并集成 PCL 稠密建图与 ROS Noetic RViz 可视化的工程汇总仓，在 `CMakeLists.txt` 中向核心共享库 `orb_slam3` 加入了 `src/SlamDataPub.cc` 与 `src/PointCloudMapping.cc`（强依赖 `PCL 1.13`、`Eigen3 >= 3.3.7`、`OpenCV 4.2`、`Pangolin 0.6` 与 `catkin`），并编译 `Examples/ROS/` 下的 `ros_mono`、`ros_stereo` 与 `ros_rgbd_mapping` 节点。其中 `ros_rgbd_mapping.cc` 通过 `ImagePub` 读取 `associate.txt` 发布的 RGB/深度图像，同时由 `ImageGrabber` 经 `message_filters::sync_policies::ApproximateTime` 订阅回传 `ORB_SLAM3::System::TrackRGBD`，并默认输出 `vslam.pcd` 点云与 `KeyFrameTrajectory.txt`。仓库附带 `GPL-3.0` 的 `LICENSE`（沿用 ORB-SLAM3，而 `package.xml` 标注为 `BSD`），README 明确指出 launch 与 scripts 中含本地硬编码路径需按需修改。
- [README.md](https://github.com/LeonardoDiCaprio1/Map_ORBSLAM_ROS/blob/fbafe0414a564505fa0d37a659e2e65eee10eede/README.md)
- [CMakeLists.txt](https://github.com/LeonardoDiCaprio1/Map_ORBSLAM_ROS/blob/fbafe0414a564505fa0d37a659e2e65eee10eede/CMakeLists.txt)
- [Examples/ROS/ros_rgbd_mapping.cc](https://github.com/LeonardoDiCaprio1/Map_ORBSLAM_ROS/blob/fbafe0414a564505fa0d37a659e2e65eee10eede/Examples/ROS/ros_rgbd_mapping.cc)
- [build.sh](https://github.com/LeonardoDiCaprio1/Map_ORBSLAM_ROS/blob/fbafe0414a564505fa0d37a659e2e65eee10eede/build.sh)
