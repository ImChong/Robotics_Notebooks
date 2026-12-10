# zhujun3753/i-octree：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/zhujun3753/i-octree
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交下的 `README.md`、`LICENSE`、`CMakeLists.txt`、`run.sh`、`demo.py`、`plot_time.py`、`examples/time_compare.cpp`、`octree_map/__init__.py`、`octree_map/octree_map.cpp`、`octree_map/octree_map.hpp` 与 `octree_map/Octree.hpp`。
- **通读：** 已完成
- **核对的提交：** `5b640e05dab23230207dd849eb1549b5074d1a0e`
- **README：** https://github.com/zhujun3753/i-octree/blob/5b640e05dab23230207dd849eb1549b5074d1a0e/README.md
- **维护方短描述：** \[ICRA2024\] Implementation of A Fast, Lightweight, and Dynamic Octree for Proximity Search
- **文档段落：** 入门指引、评测说明
- **核对结论：** 该仓库为 ICRA 2024 论文《i-Octree》的官方实现，提供一种面向三维点云邻近搜索的轻量动态八叉树数据结构，支持实时点云插入、AABB 包围盒删除、树上降采样与快速 k-NN / 半径近邻搜索。代码包含纯 C++ 头文件核心与对比基准（`octree2/Octree.h` 与 `examples/time_compare.cpp`，需配合 PCL 1.8 与自行克隆的 `ikd-Tree` 编译对比），以及通过 `TORCH_LIBRARY(octree_map, m)` 封装 `OctreeMap` C++ 自定义类并由 `demo.py` 调用的 PyTorch Python 绑定（`octree_map/`）。仓库因引用 `ikd-Tree` 而在顶层 `LICENSE` 与 README 声明 GPL-2.0 协议（`octree_map/` 源码头部保留 MIT 版权注释）；本次仅做静态源码核对，未执行 CMake 编译、Python 绑定测试或耗时基准运行。
- [octree_map/Octree.hpp](https://github.com/zhujun3753/i-octree/blob/5b640e05dab23230207dd849eb1549b5074d1a0e/octree_map/Octree.hpp)
- [octree_map/octree_map.cpp](https://github.com/zhujun3753/i-octree/blob/5b640e05dab23230207dd849eb1549b5074d1a0e/octree_map/octree_map.cpp)
- [demo.py](https://github.com/zhujun3753/i-octree/blob/5b640e05dab23230207dd849eb1549b5074d1a0e/demo.py)
- [examples/time_compare.cpp](https://github.com/zhujun3753/i-octree/blob/5b640e05dab23230207dd849eb1549b5074d1a0e/examples/time_compare.cpp)
