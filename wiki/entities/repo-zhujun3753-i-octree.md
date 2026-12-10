---
type: entity
status: complete
project_id: repo-zhujun3753-i-octree
updated: '2026-12-10'
tags:
- repo
- github
summary: zhujun3753/i-octree 的独立仓库级详情；ICRA 2024 面向快速 k-NN 与动态增删更新的轻量八叉树及 PyTorch C++ 绑定实现。
code: https://github.com/zhujun3753/i-octree
repository_owner: zhujun3753
original:
- ../../sources/repos/repo-zhujun3753-i-octree.md
sources:
- ../../sources/repos/repo-zhujun3753-i-octree.md
related:
- ../methods/visual-3d-reconstruction.md
- ../methods/robot-visual-perception.md
---

# i-octree 仓库详情 | zhujun3753/i-octree

## 一句话定义

`zhujun3753/i-octree` 是 ICRA 2024 论文《i-Octree: A Fast, Lightweight, and Dynamic Octree for Proximity Search》的官方开源实现，提出一种基于叶节点局域连续存储和树上局部更新的动态八叉树结构，用于加速激光雷达 SLAM 与三维感知中的近邻检索和动态地图维护。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| k-NN | k-Nearest Neighbors | `knn_nearest_search` 实现的 k 近邻点云检索 |
| AABB | Axis-Aligned Bounding Box | 用于局部区域点云批量删除的轴对齐包围盒 |
| PCL | Point Cloud Library | `examples/time_compare.cpp` 对比基准依赖的 C++ 点云库（1.8） |
| JIT / Custom Class | PyTorch `TORCH_LIBRARY` Custom Class | `octree_map.cpp` 向 Python 暴露 `OctreeMap` 的扩展机制 |

## 为什么重要

在 LiDAR 里程计与稠密场景建图中，地图点云需要高频动态插入、体素降采样与 k-NN 搜索（典型代表为 `ikd-Tree`）。`i-Octree` 改用叶子节点空间连续存储策略并仅在局部子树触发更新或缩容，在减小内存占用的同时加快了增量更新与近邻检索速度，并且提供了可直接接入深度学习流水线的 PyTorch C++ 扩展绑定。

## 核心机制与资料入口

仓库同时提供 C++ 基准实验（`octree2/` + `examples/`）与 PyTorch Python 扩展（`octree_map/` + `demo.py`）：

1. **核心模板八叉树（`octree_map/Octree.hpp`、`octree2/Octree.h`）**：`thuni::Octree` 采用全模板化设计以兼容任意点类型与容器，内部利用 `MANUAL_HEAP`（维护最大距离在堆顶的固定容量优先队列）加速 k-NN 与半径近邻搜索，支持设置 `min_extent`、`bucket_size` 与树上降采样（`down_size`）。
2. **PyTorch C++ 绑定与属性管理（`octree_map/`、`demo.py`）**：`octree_map.cpp` 通过 `TORCH_LIBRARY(octree_map, m)` 导出 `OctreeMap` 类（继承 `torch::CustomClassHolder`），提供 `add_pts_with_attr_cpu`、`add_pts_with_attr_cpu2`、`nearest_search`、`knn_nearest_search`、`radius_neighbors`、`get_data`、`get_size` 与 `clear` 方法；`octree_map/__init__.py` 自动加载编译好的 `build/liboctree_map.so`。`demo.py` 演示将带属性点云（如 9 维张量）插入 `OctreeMap`，并与 `scipy.spatial.KDTree` 进行耗时对比写入 `results.txt`。
3. **C++ 对比基准（`CMakeLists.txt`、`examples/time_compare.cpp`、`plot_time.py`）**：在自行克隆 `hku-mars/ikd-Tree` 后，编译 `time_compare` 可执行文件，对比 `ikd-Tree`、`pcl::octree` 与 `i-Octree` 在随机点插入、箱体删除、k-NN 与半径检索上的耗时，并用 `plot_time.py` 绘制带局部放大视窗的对比图。

### 项目流程

```mermaid
flowchart LR
    A["输入三维点云 / 带属性张量"] --> B["octree_map 局部体素与树上降采样"]
    B --> C["thuni::Octree 叶节点连续存储与动态插入/AABB删除"]
    C --> D["基于 MANUAL_HEAP 的 k-NN / 半径近邻搜索"]
    D --> E["输出张量结果 (demo.py) 或基准耗时对比 (time_compare / plot_time.py)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Py as "demo.py (Python 调用方)"
    participant Init as "octree_map/__init__.py"
    participant Wrap as "OctreeMap (octree_map.hpp/cpp)"
    participant Core as "thuni::Octree / MANUAL_HEAP"

    Py->>Init: "import octree_map 加载 build/liboctree_map.so"
    Init->>Wrap: "实例化 torch.classes.octree_map.OctreeMap()"
    Py->>Wrap: "add_pts_with_attr_cpu2(pts, param) 插入 3D 点与体素过滤"
    Wrap->>Core: "插入 thuni::Octree 叶节点并维护树上降采样"
    Py->>Wrap: "knn_nearest_search(query_pts, k) 或 radius_neighbors(...)"
    Wrap->>Core: "遍历八叉树节点并由 MANUAL_HEAP 维护候选近邻"
    Core-->>Py: "返回最近邻坐标/属性张量并记录耗时至 results.txt"
```

> 图依据：`demo.py`、`octree_map/__init__.py`、`octree_map/octree_map.cpp`、`octree_map/octree_map.hpp` 与 `octree_map/Octree.hpp`。

## 工程实践

- **编译前置修改**：运行 `octree_map/bash build.sh` 前，README 与 `run.sh` 均明确要求手动修改 `octree_map/CMakeLists.txt` 中的 `CMAKE_PREFIX_PATH`（指向本地 LibTorch / PyTorch CMake 路径），依赖 Eigen、C++17 与 `torch`。
- **基准对比外部依赖**：`run.sh` 当前默认先构建 Python 绑定并执行 `demo.py`（C++ `time_compare` 部分被注释）；若要运行 `examples/time_compare.cpp`，需先按 README 在仓库根目录 `git clone git@github.com:hku-mars/ikd-Tree.git` 并具备 PCL 1.8。
- **许可协议注意**：顶层 `LICENSE` 与 README 说明因对比使用了 GPL-2.0 的 `ikd-Tree` 而采用 GPL-2.0 协议，但 `octree_map/Octree.hpp` 与 `octree_map.hpp` 文件头保留 MIT 版权声明，商业集成前须区分核心库与基准代码边界。

## 局限

本文档仅在固定提交 `5b640e0` 对 CMake 脚本、C++ 八叉树核心、`OctreeMap` 绑定与 Python 基准脚本进行静态核对，未执行 `build.sh` 编译、`demo.py` 运行或 `time_compare` 性能复测；随机点云基准表现不能直接等同于真实 LiDAR 里程计整帧配准耗时。

## 关联页面

- [visual-3d-reconstruction](../methods/visual-3d-reconstruction.md)
- [robot-visual-perception](../methods/robot-visual-perception.md)

## 参考来源

- [上游 GitHub](https://github.com/zhujun3753/i-octree)
- [核对的 README](https://github.com/zhujun3753/i-octree/blob/5b640e05dab23230207dd849eb1549b5074d1a0e/README.md)
- [核心八叉树模板 Octree.hpp](https://github.com/zhujun3753/i-octree/blob/5b640e05dab23230207dd849eb1549b5074d1a0e/octree_map/Octree.hpp)
- [PyTorch 绑定 octree_map.cpp](https://github.com/zhujun3753/i-octree/blob/5b640e05dab23230207dd849eb1549b5074d1a0e/octree_map/octree_map.cpp)
- [Python 演示与对比 demo.py](https://github.com/zhujun3753/i-octree/blob/5b640e05dab23230207dd849eb1549b5074d1a0e/demo.py)
- [档案与版本信息](../../sources/repos/repo-zhujun3753-i-octree.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
