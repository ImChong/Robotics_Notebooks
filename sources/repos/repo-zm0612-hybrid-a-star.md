# zm0612/Hybrid_A_Star：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/zm0612/Hybrid_A_Star
- **入库日期：** 2026-12-10
- **核对范围：** 已通读该提交的 `readme.md`、`readme_cn.md`、`LICENSE`、`CMakeLists.txt`、`Dockerfile`、`package.xml`、`run_docker.sh`、`launch/run_hybrid_a_star.launch`、`app/run_hybrid_astar.cpp`、`include/hybrid_a_star/hybrid_a_star_flow.h`、`src/hybrid_a_star_flow.cpp`、`include/hybrid_a_star/hybrid_a_star.h` 与 `src/hybrid_a_star.cpp`。
- **通读：** 已完成
- **核对的提交：** `23ff793d19b1cd4cc2aa30efd9235c13a8f6a543`
- **README：** https://github.com/zm0612/Hybrid_A_Star/blob/23ff793d19b1cd4cc2aa30efd9235c13a8f6a543/readme.md
- **维护方短描述：** Hybrid A Star algorithm C++ implementation
- **文档段落：** 入门指引、引用信息
- **核对结论：** 该仓库为基于 ROS1 Noetic 与 C++14 的 Hybrid A* 运动学路径规划与后端轨迹优化实现，通过 `CMakeLists.txt` 编译共享库 `PATH_SEARCHER_LIB` 与可执行节点 `run_hybrid_astar`，并提供一键 X11 可视化 Docker 环境（`Dockerfile`、`run_docker.sh`）。核心规划流程封装在 `HybridAStarFlow` 中：先加载 `/map` 栅格并构建带符号 ESDF，随后响应 RViz 发布的 `/initialpose` 与 `/move_base_simple/goal`，前端由 `HybridAStar` 基于自行车运动学离散扩展、Bresenham 矩形碰撞检测（`LineCheck`）及 Reeds-Shepp 解析扩展（`RSPath`）搜索可行路径；后端（`PostProcess`）先经 `PathProcessor::RemoveRedundantReversals` 折叠短距离冗余倒车尖点，再调用基于 Ceres Solver 的 `TrajectoryOptimizer` 多轮优化平滑度、参考偏差、覆盖圆 ESDF 避障、曲率及弧长并重采样。GitHub 元数据将许可识别为 `NOASSERTION`，但仓库 `LICENSE` 与 `package.xml` 明确声明为 3-clause BSD 许可（Copyright 2022 Zhang Zhimeng）。

## 核对的源码与文档入口

- [app/run_hybrid_astar.cpp](https://github.com/zm0612/Hybrid_A_Star/blob/23ff793d19b1cd4cc2aa30efd9235c13a8f6a543/app/run_hybrid_astar.cpp)
- [src/hybrid_a_star_flow.cpp](https://github.com/zm0612/Hybrid_A_Star/blob/23ff793d19b1cd4cc2aa30efd9235c13a8f6a543/src/hybrid_a_star_flow.cpp)
- [src/hybrid_a_star.cpp](https://github.com/zm0612/Hybrid_A_Star/blob/23ff793d19b1cd4cc2aa30efd9235c13a8f6a543/src/hybrid_a_star.cpp)
- [launch/run_hybrid_a_star.launch](https://github.com/zm0612/Hybrid_A_Star/blob/23ff793d19b1cd4cc2aa30efd9235c13a8f6a543/launch/run_hybrid_a_star.launch)
- [CMakeLists.txt](https://github.com/zm0612/Hybrid_A_Star/blob/23ff793d19b1cd4cc2aa30efd9235c13a8f6a543/CMakeLists.txt)
