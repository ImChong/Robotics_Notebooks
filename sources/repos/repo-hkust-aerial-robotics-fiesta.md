# HKUST-Aerial-Robotics/FIESTA：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/HKUST-Aerial-Robotics/FIESTA
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交下的 `README.md`、`LICENSE`、`CMakeLists.txt`、`package.xml`、`launch/demo.launch`、`launch/cow_and_lady.launch`、`include/Fiesta.h`、`src/ESDFMap.cpp`、`src/raycast.cpp` 与 `test/test_fiesta.cpp`。
- **通读：** 已完成
- **核对的提交：** `d01ce1b4602340a417a68ec7bb5f6b5a6790207e`
- **README：** https://github.com/HKUST-Aerial-Robotics/FIESTA/blob/d01ce1b4602340a417a68ec7bb5f6b5a6790207e/README.md
- **维护方短描述：** Fast Incremental Euclidean Distance Fields for Online Motion Planning of Aerial Robots
- **文档段落：** 入门指引
- **核对结论：** 该仓库为 IROS 2019 论文《FIESTA》的官方 ROS C++17 实现，面向空中机器人在线运动规划提供高速增量式欧氏符号距离场（ESDF）建图系统。核心入口 `test/test_fiesta.cpp` 实例化模板类 `fiesta::Fiesta`，通过 ROS 订阅深度图或点云与位姿/变换消息，经过时间同步、光线投射（`raycast.cpp`）及双更新队列（插入队列与删除队列）搭配双向链表和 BFS 框架在 `ESDFMap` 上局部增量维护距离场并定时发布切片与占用可视化。仓库采用 MIT 协议，依赖 Eigen3、PCL 1.7、OpenCV 与 ROS catkin；本次仅完成静态源码与启动配置核对，未执行 catkin 编译或 `cow_and_lady.launch` 数据集回放测试。
- [CMakeLists.txt](https://github.com/HKUST-Aerial-Robotics/FIESTA/blob/d01ce1b4602340a417a68ec7bb5f6b5a6790207e/CMakeLists.txt)
- [include/Fiesta.h](https://github.com/HKUST-Aerial-Robotics/FIESTA/blob/d01ce1b4602340a417a68ec7bb5f6b5a6790207e/include/Fiesta.h)
- [src/ESDFMap.cpp](https://github.com/HKUST-Aerial-Robotics/FIESTA/blob/d01ce1b4602340a417a68ec7bb5f6b5a6790207e/src/ESDFMap.cpp)
- [launch/cow_and_lady.launch](https://github.com/HKUST-Aerial-Robotics/FIESTA/blob/d01ce1b4602340a417a68ec7bb5f6b5a6790207e/launch/cow_and_lady.launch)
