# ethz-asl/voxblox：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/ethz-asl/voxblox
- **入库日期：** 2026-12-10
- **核对范围：** 在提交 `c8066b04` 核对 `README.md`、`LICENSE`、`voxblox/package.xml`、`voxblox_msgs/package.xml`、`voxblox_ros/package.xml`、`voxblox_rviz_plugin/package.xml`、`voxblox_ros/CMakeLists.txt`、`voxblox_ros/include/voxblox_ros/tsdf_server.h`、`voxblox_ros/include/voxblox_ros/esdf_server.h`、`voxblox_ros/src/esdf_server_node.cc`、`voxblox_ros/launch/cow_and_lady_dataset.launch`、`voxblox_ros/launch/eval/*.launch` 与 `voxblox/src/utils/evaluation_utils.cc`
- **通读：** 已完成
- **核对的提交：** `c8066b04075d2fee509de295346b1c0b788c4f38`
- **README：** https://github.com/ethz-asl/voxblox/blob/c8066b04075d2fee509de295346b1c0b788c4f38/README.md
- **维护方短描述：** A library for flexible voxel-based mapping, mainly focusing on truncated and Euclidean signed distance fields.
- **核对结论：** 该仓库（BSD-3-Clause 许可）实现了基于 CPU 体素哈希层的增量式 TSDF 与 ESDF 三维建图库，并围绕 Catkin 划分为核心库 `voxblox`、消息包 `voxblox_msgs`、ROS 节点包 `voxblox_ros` 及可视化插件 `voxblox_rviz_plugin`。`voxblox_ros/CMakeLists.txt` 基于 C++14 与 `catkin_simple` 编译 `tsdf_server`、`esdf_server`、`intensity_server`、`voxblox_eval`、`simulation_eval` 与 `visualize_tsdf` 等可执行节点；运行时由 `TsdfServer` 接收 `sensor_msgs::PointCloud2` 与 TF/位姿变换增量积分 TSDF 并周期生成 Marching Cubes 网格，`EsdfServer` 继承 `TsdfServer` 并以定时/增量方式直接从 TSDF 层更新 ESDF 层以供规划使用。核心 C++ 库依赖 `eigen_catkin`、`gflags_catkin`、`glog_catkin`、`minkindr` 与 `protobuf_catkin`（支持 `.vxblx` 层序列化），而网格生成派生自 OpenChisel。
- [README.md](https://github.com/ethz-asl/voxblox/blob/c8066b04075d2fee509de295346b1c0b788c4f38/README.md)
- [voxblox_ros/CMakeLists.txt](https://github.com/ethz-asl/voxblox/blob/c8066b04075d2fee509de295346b1c0b788c4f38/voxblox_ros/CMakeLists.txt)
- [voxblox_ros/include/voxblox_ros/tsdf_server.h](https://github.com/ethz-asl/voxblox/blob/c8066b04075d2fee509de295346b1c0b788c4f38/voxblox_ros/include/voxblox_ros/tsdf_server.h)
- [voxblox_ros/include/voxblox_ros/esdf_server.h](https://github.com/ethz-asl/voxblox/blob/c8066b04075d2fee509de295346b1c0b788c4f38/voxblox_ros/include/voxblox_ros/esdf_server.h)
