---
type: entity
status: complete
project_id: repo-octomap-octomap
updated: '2026-12-10'
tags:
- repo
- github
summary: OctoMap/octomap 的独立仓库级详情；梳理基于八叉树的概率 3D 占据建图库、dynamicEDT3D 增量距离场与 octovis 可视化器的 CMake 结构、核心 API 及多子包许可边界。
code: https://github.com/OctoMap/octomap
repository_owner: OctoMap
original:
- ../../sources/repos/repo-octomap-octomap.md
sources:
- ../../sources/repos/repo-octomap-octomap.md
related:
- ../methods/visual-3d-reconstruction.md
- ../methods/robot-visual-perception.md
---

# octomap 仓库详情 | OctoMap/octomap

## 一句话定义

`OctoMap/octomap` 是机器人三维感知与导航中广泛采用的基于八叉树（Octree）的概率 3D 占据地图框架，仓库同时包含核心库 `octomap`、增量 3D 欧氏距离场库 `dynamicEDT3D` 与可视化工具 `octovis`。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| Octree | Octal Tree | 八叉树，将三维空间递归八分以实现紧凑多分辨率体素存储 |
| EDT | Euclidean Distance Transform | 欧氏距离变换，`dynamicEDT3D` 借助 OctoMap 变更检测实现 3D 增量更新 |
| BT | Binary Tree (`.bt`) | OctoMap 的最大似然剪枝二进制地图文件格式，仅保留占据/自由状态 |
| Log-Odds | Logarithm of Odds | 对数几率概率表示法，用于传感器光线投射下的增量贝叶斯占据更新 |

## 为什么重要

在无人机避障、移动机器人路径规划与 ROS/MoveIt 碰撞检测中，固定网格体素地图在室外大场景下内存开销巨大且难以动态调整分辨率。OctoMap 通过对数几率概率融合与无损八叉树剪枝解决未知/自由/占据三态表达问题，且配套的 `dynamicEDT3D` 可直接提供碰撞代价所需的局部欧氏距离场，成为机器人 3D 占据建图事实标准之一。

## 核心机制与资料入口

仓库默认分支为 `devel`（当前 `octomap-distribution` 版本 `2.0.1`），顶层 `CMakeLists.txt` 可一键联合或按开关（`BUILD_OCTOVIS_SUBPROJECT`、`BUILD_DYNAMICETD3D_SUBPROJECT`）编译三个子工程：

1. **`octomap` 核心建图库（`octomap/`，New BSD 协议）**：
   - `AbstractOcTree`（`octomap/src/AbstractOcTree.cpp`）定义统一文件头（`.ot`）序列化与按类型工厂创建接口（`createTree`）。
   - `AbstractOccupancyOcTree`（`octomap/src/AbstractOccupancyOcTree.cpp`）封装概率建图默认阈值（占据阈值 `0.5`、命中概率 `0.7`、未命中 `0.4`、夹紧范围 `0.1192 ~ 0.971`），并在 `writeBinary()` 中执行 `toMaxLikelihood()` 与 `prune()` 导出紧凑 `.bt` 二进制地图。
   - `OcTree` 与 `ColorOcTree`（支持子节点颜色均值聚合与忽略颜色的占据等价剪枝）提供三维体素更新（`updateNode`、`insertPointCloud`）与查询接口；附带 `simple_example`、`eval_octree_accuracy` 等示例及评测工具。
2. **`dynamicEDT3D` 增量距离场库（`dynamicEDT3D/`，New BSD 协议）**：
   - `dynamicEDT3D.cpp` 利用多桶优先队列在有界范围内增量维护 3D 欧氏距离变换，并可绑定 OctoMap 变更检测结果只更新发生变化的区域。
3. **`octovis` 三维查看器（`octovis/`，GPL-2.0 协议）**：
   - `octovis/src/main.cpp` 基于 Qt5 与 `libQGLViewer` 启动 `octomap::ViewerGui`，支持加载 `.bt`/`.ot` 地图文件与设定树深度截断参数查看自由/占据体素。

### 构建与建图流程

```mermaid
flowchart LR
    A["CMake 顶层构建 (octomap / octovis / dynamicEDT3D)"] --> B["输入位姿点云 (ScanGraph / 传感器测量)"]
    B --> C["OcTree / ColorOcTree 对数几率更新与 prune() 剪枝"]
    C --> D["导出 .ot / .bt 地图或触发 dynamicEDT3D 增量距离更新"]
    D --> E["octovis ViewerGui 可视化 / eval_octree_accuracy 精度评测"]
```

## 源码运行时序图

以下展示 `octomap/src/simple_example.cpp` 的核心建图写入时序及 `octovis/src/main.cpp` 的地图加载可视化时序：

```mermaid
sequenceDiagram
    autonumber
    participant App as "simple_example / eval_octree_accuracy"
    participant Tree as "OcTree (AbstractOccupancyOcTree)"
    participant File as "simple_tree.bt"
    participant Viewer as "octovis (octovis/src/main.cpp)"
    participant GUI as "octomap::ViewerGui"

    App->>Tree: 创建 OcTree(0.1) (初始化 log-odds 夹紧与命中阈值)
    loop 写入占据与自由观测体素
        App->>Tree: updateNode(endpoint, true / false) 或 insertPointCloud()
    end
    App->>Tree: search(query) 查询点占据概率 getOccupancy()
    App->>Tree: writeBinary("simple_tree.bt") (toMaxLikelihood + prune)
    Tree-->>File: 写出二进制八叉树文件

    Viewer->>GUI: 解析 filename 与 depth 参数并实例化 ViewerGui
    GUI->>File: 读取 .bt / .ot 八叉树结构
    Viewer->>GUI: show() & app.exec() 进入交互渲染循环
```

> 图依据：`CMakeLists.txt`、`octomap/src/AbstractOccupancyOcTree.cpp`、`octomap/src/simple_example.cpp`、`octomap/src/eval_octree_accuracy.cpp` 与 `octovis/src/main.cpp` 源码。

## 工程实践

- **子工程许可证差异（关键）**：虽然 `octomap` 与 `dynamicEDT3D` 均为商业友好的 **New BSD** 协议，但可视化模块 `octovis` 为 **GPL-2.0** 协议。若仅将核心库嵌入闭源或商业产品，可通过 CMake 选项 `-DBUILD_OCTOVIS_SUBPROJECT=OFF` 或仅在 `octomap/` 子目录内构建以隔离 GPL 依赖。
- **支持多种构建与集成方式**：除顶层 CMake 与 Catkin/ROS 包集成（提供 `octomap-config.cmake` 与 `pkg-config`）外，README 说明亦可通过 `vcpkg install octomap` 安装；`octovis` 现已默认迁移至 Qt5（`libqglviewer-dev-qt5`）。

## 局限

本文档是对上游提交 `abb7291151` 的静态源码与构建配置核对，并非本地编译或测试报告。未实际执行 `cmake`/`make` 与 `ctest`，也未在实测扫描数据集上运行 `eval_octree_accuracy` 或 `dynamicEDT3D` 基准测试。

## 关联页面

- [visual-3d-reconstruction](../methods/visual-3d-reconstruction.md)
- [robot-visual-perception](../methods/robot-visual-perception.md)

## 参考来源

- [上游 GitHub](https://github.com/OctoMap/octomap)
- [核对的 README](https://github.com/OctoMap/octomap/blob/abb72911516bc52772c38c83ee4a789a23336e6d/README.md)
- [顶层构建脚本 CMakeLists.txt](https://github.com/OctoMap/octomap/blob/abb72911516bc52772c38c83ee4a789a23336e6d/CMakeLists.txt)
- [占据八叉树基类 AbstractOccupancyOcTree.cpp](https://github.com/OctoMap/octomap/blob/abb72911516bc52772c38c83ee4a789a23336e6d/octomap/src/AbstractOccupancyOcTree.cpp)
- [入门示例 simple_example.cpp](https://github.com/OctoMap/octomap/blob/abb72911516bc52772c38c83ee4a789a23336e6d/octomap/src/simple_example.cpp)
- [档案与版本信息](../../sources/repos/repo-octomap-octomap.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
