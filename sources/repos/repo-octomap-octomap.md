# OctoMap/octomap：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/OctoMap/octomap
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、`README.md`、顶层 `CMakeLists.txt`、`octomap/README.md`、`octomap/package.xml`、`dynamicEDT3D/package.xml`、`octovis/package.xml`、`octomap/src/AbstractOcTree.cpp`、`octomap/src/AbstractOccupancyOcTree.cpp`、`octomap/src/ColorOcTree.cpp`、`octomap/src/simple_example.cpp`、`octomap/src/eval_octree_accuracy.cpp`、`octovis/src/main.cpp` 与 `dynamicEDT3D/src/dynamicEDT3D.cpp`（提交 `abb7291151`）。
- **通读：** 已完成
- **核对的提交：** `abb72911516bc52772c38c83ee4a789a23336e6d`
- **README：** https://github.com/OctoMap/octomap/blob/abb72911516bc52772c38c83ee4a789a23336e6d/README.md
- **维护方短描述：** An Efficient Probabilistic 3D Mapping Framework Based on Octrees. Contains the main OctoMap library, the viewer octovis, and dynamicEDT3D.
- **核对结论：** OctoMap（`octomap-distribution` 版本 `2.0.1`）是机器人领域经典的基于八叉树（Octree）的概率三维占据栅格建图 C++ 框架，顶层 CMake 统一组织三个子工程：核心建图库 `octomap`、三维增量欧氏距离场库 `dynamicEDT3D`（`dynamic_edt_3d`）以及基于 Qt5 + libQGLViewer 的可视化器 `octovis`。核心类体系以 `AbstractOcTree` 与 `AbstractOccupancyOcTree` 为基类，提供对数几率（log-odds）概率更新、动态剪枝（`prune`）与紧凑 `.bt` 二进制八叉树读写，并支持彩色体素树 `ColorOcTree` 与精度评测工具 `eval_octree_accuracy` 等 CLI 可执行文件。仓库各子工程采用不同许可证：`octomap` 与 `dynamicEDT3D` 采用 New BSD 协议，而 `octovis` 采用 GPL-2.0 协议（顶层仓库未单独放置统一 LICENSE 文件）。本次核对仅基于静态源码与 CMake 配置检查，未执行本地编译或测试。
- [README.md](https://github.com/OctoMap/octomap/blob/abb72911516bc52772c38c83ee4a789a23336e6d/README.md)
- [CMakeLists.txt](https://github.com/OctoMap/octomap/blob/abb72911516bc52772c38c83ee4a789a23336e6d/CMakeLists.txt)
- [octomap/src/simple_example.cpp](https://github.com/OctoMap/octomap/blob/abb72911516bc52772c38c83ee4a789a23336e6d/octomap/src/simple_example.cpp)
- [octovis/src/main.cpp](https://github.com/OctoMap/octomap/blob/abb72911516bc52772c38c83ee4a789a23336e6d/octovis/src/main.cpp)
