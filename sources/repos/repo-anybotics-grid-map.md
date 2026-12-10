# ANYbotics/grid_map：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/ANYbotics/grid_map
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓库主页与 `c4e64e8d703fc668f0d376a9dbf670f54af4889f` 提交下的 `README.md`、各子包 `package.xml`（`grid_map` / `grid_map_core` / `grid_map_costmap_2d` / `grid_map_cv` / `grid_map_demos` / `grid_map_filters` / `grid_map_loader` / `grid_map_msgs` / `grid_map_octomap` / `grid_map_pcl`）、`grid_map_core/include/grid_map_core/GridMap.hpp`、`grid_map_demos/src/simple_demo_node.cpp`、`grid_map_demos/src/FiltersDemo.cpp` 与 `grid_map_demos/launch/filters_demo.launch`。
- **通读：** 已完成
- **核对的提交：** `c4e64e8d703fc668f0d376a9dbf670f54af4889f`
- **README：** https://github.com/ANYbotics/grid_map/blob/c4e64e8d703fc668f0d376a9dbf670f54af4889f/README.md
- **维护方短描述：** Universal grid map library for mobile robotic mapping
- **文档段落：** Overview、Publications、Packages、Installation、Conventions、Iterators、Filters、RViz Plugin
- **核对结论：** 该仓库（v1.7.18，BSD-3-Clause 许可）是面向移动机器人粗糙地形建图的多层 2.5D 栅格地图 C++ 库与 ROS 1（`catkin`）功能包集。核心类 `grid_map::GridMap` 基于 Eigen 矩阵与二维环形缓冲区存储多图层浮点数据，可在机器人移动时无内存拷贝地重定位地图，并配套多种区域迭代器及 ROS/OpenCV/PCL/OctoMap/Costmap2D 转换接口。运行时通过 `grid_map_demos` 下的 `simple_demo_node`、`filters_demo`（基于 ROS `filters::FilterChain<grid_map::GridMap>`）等节点以及 `grid_map_visualization` / `grid_map_rviz_plugin` 进行滤波处理与可视化，文档同时提示 `PointCloud2` 转换在部分方向上存在单向限制。
- [README.md](https://github.com/ANYbotics/grid_map/blob/c4e64e8d703fc668f0d376a9dbf670f54af4889f/README.md)
- [grid_map_core/include/grid_map_core/GridMap.hpp](https://github.com/ANYbotics/grid_map/blob/c4e64e8d703fc668f0d376a9dbf670f54af4889f/grid_map_core/include/grid_map_core/GridMap.hpp)
- [grid_map_demos/src/FiltersDemo.cpp](https://github.com/ANYbotics/grid_map/blob/c4e64e8d703fc668f0d376a9dbf670f54af4889f/grid_map_demos/src/FiltersDemo.cpp)
- [grid_map_demos/launch/filters_demo.launch](https://github.com/ANYbotics/grid_map/blob/c4e64e8d703fc668f0d376a9dbf670f54af4889f/grid_map_demos/launch/filters_demo.launch)
