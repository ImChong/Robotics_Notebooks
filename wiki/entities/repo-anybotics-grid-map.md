---
type: entity
status: complete
project_id: repo-anybotics-grid-map
updated: '2026-12-10'
tags:
- repo
- github
summary: ANYbotics/grid_map 的独立仓库级详情；基于 Eigen 二维环形缓冲区的多层 2.5D 栅格地图 C++ 库与 ROS 1 功能包集，记录核心数据结构、滤波器链、转换生态与核对边界。
code: https://github.com/ANYbotics/grid_map
repository_owner: ANYbotics
original:
- ../../sources/repos/repo-anybotics-grid-map.md
sources:
- ../../sources/repos/repo-anybotics-grid-map.md
related:
- ../methods/robot-navigation-workflow.md
- ../methods/robot-state-estimation-workflow.md
---

# grid_map 仓库详情 | ANYbotics/grid_map

## 一句话定义

`ANYbotics/grid_map` 是面向移动机器人崎岖地形建图的通用多层 2.5D 栅格地图 C++ 库与 ROS 1（`catkin`）功能包集合，采用基于 Eigen 的二维环形缓冲区实现地图随机器人移动的高效无拷贝重定位。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| PCL | Point Cloud Library | 点云库，通过 `grid_map_pcl` 实现点云与多层栅格地图互转 |
| SDF | Signed Distance Field | 有符号距离场，仓库内置 `grid_map_sdf` 与 `SdfDemo` 支持距障碍/表面距离场生成 |
| RViz | ROS Visualization | ROS 三维可视化工具，通过 `grid_map_rviz_plugin` 渲染 3D 高程表面图 |
| NaN | Not a Number | 栅格中用于标记未观测或无效单元的默认浮点值 |

## 为什么重要

足式机器人与越野移动平台在通行性评估时不仅需要单一占用栅格，还需在同一地理网格上同步维护高程、方差、法向量、摩擦系数、落足质量与代价等多维图层。`ANYbotics/grid_map` 是 `elevation_mapping` 等经典系统的底层核心库，也是 ROS 生态中 2.5D 地形表示与滤波链处理（`filters::FilterChain`）的事实参考实现。

## 核心机制与资料入口

项目通过元功能包 `grid_map`（版本 `1.7.18`）组织十余个职责解耦的子包：

- **无 ROS 依赖核心库（`grid_map_core`）**：核心类 `grid_map::GridMap` 以字符串键管理任意数量的 `Eigen::MatrixXf`（`Matrix`）图层，内部通过 `BufferRegion` 与起始索引偏移实现二维环形缓冲区（Circular Buffer），支持在不搬移内存的前提下随机器人位姿移动地图边界；同时提供 `GridMapIterator`、`CircleIterator`、`EllipseIterator`、`PolygonIterator`、`LineIterator`、`SpiralIterator`、`SubmapIterator` 等多种区域迭代器与三次插值。
- **生态消息与转换桥接**：`grid_map_msgs` 定义 `GridMap` ROS 消息；`grid_map_ros` 负责 `GridMapRosConverter` 与 ROS 消息（`PointCloud2`、`OccupancyGrid`、`GridCells`）互转；`grid_map_cv` 提供 OpenCV 图像与 `InpaintFilter`；`grid_map_costmap_2d`、`grid_map_octomap`、`grid_map_pcl` 分别对接导航代价地图、OctoMap 与 PCL 点云。
- **可组合滤波器链与可视化（`grid_map_filters`、`grid_map_demos`、`grid_map_rviz_plugin`）**：基于 ROS `filters::FilterChain<grid_map::GridMap>` 与内置 `EigenLab` 表达式解析器，通过 YAML 配置串联阈值、法向量估计、平滑、空洞修复与核卷积等滤波步骤。

### 项目流程

```mermaid
flowchart LR
    Input["多源输入 (Image / OctoMap / PCL / Costmap2D)"] -->|"GridMapRosConverter / CvConverter"| Core["grid_map::GridMap (Eigen 多图层 + 2D 环形缓冲区)"]
    Core -->|"grid_map_filters (FilterChain + EigenLab)"| Filtered["滤波后地图 (法向量 / 坡度 / 通行性图层)"]
    Filtered -->|"GridMapRosConverter::toMessage"| Vis["grid_map_msgs/GridMap -> RViz 插件与下游规划"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Launch as "roslaunch (filters_demo.launch)"
    participant ImgNode as "image_to_gridmap_demo"
    participant Demo as "FiltersDemo (FiltersDemo.cpp)"
    participant Chain as "filters::FilterChain (grid_map_filters)"
    participant Conv as "GridMapRosConverter"

    Launch->>Demo: 启动 filters_demo 并加载 YAML 滤波器链配置
    Demo->>Chain: filterChain_.configure(filterChainParametersName_, nh)
    ImgNode->>Demo: 发布 /image_to_gridmap_demo/grid_map 消息
    Demo->>Conv: GridMapRosConverter::fromMessage(message, inputMap)
    Conv-->>Demo: 返回 grid_map::GridMap
    Demo->>Chain: filterChain_.update(inputMap, outputMap)
    Chain-->>Demo: 输出附加滤波图层后的 outputMap
    Demo->>Conv: GridMapRosConverter::toMessage(outputMap, outputMessage)
    Demo->>Demo: publisher_.publish(outputMessage) 发布 filtered_map
```

*图依据：`grid_map_demos/launch/filters_demo.launch`、`grid_map_demos/src/FiltersDemo.cpp` 与 `grid_map_core/include/grid_map_core/GridMap.hpp`。*

## 工程实践

- **环形缓冲区与坐标约定**：调用 `GridMap::move()` 移动地图中心仅移动环形索引，新露出的区域填充 `NaN`（可从文档图示 `move_method.gif` 对比 `setPosition()` 的清零行为），遍历单元时推荐使用内置迭代器配合 `isValid()` 跳过未观测单元。
- **ROS 版本与构建系统**：当前核对的 `master` 分支使用 ROS 1 `catkin`（`package.xml` format 2）；`PointCloud2` 转换在 README 中明确标注存在单向转换限制（见上游 issue #158）。
- **表达能力与性能**：`grid_map_filters` 依赖 TBB、OpenCV 与 `EigenLab`，允许在 YAML 中直接写矩阵表达式生成新图层，适合快速原型，但高频大地图需注意滤波器链内存拷贝与线程配置。

## 局限

- 本页基于固定提交 `c4e64e8d703f` 的源码与配置文件静态核对，未在本环境搭建 ROS 1 `catkin` 工作空间编译或运行 `grid_map_demos` 节点及 `gtest` 单元测试。
- 仓库以 BSD-3-Clause 开源发布，但 README 明确说明其为研究导向代码（disclaimed fitness），跨子包依赖（如 `octomap`、`pcl_ros`、`costmap_2d`）在集成时需分别核对目标系统版本兼容性。

## 关联页面

- [robot-navigation-workflow](../methods/robot-navigation-workflow.md)
- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/ANYbotics/grid_map)
- [核对的 README](https://github.com/ANYbotics/grid_map/blob/c4e64e8d703fc668f0d376a9dbf670f54af4889f/README.md)
- [GridMap.hpp](https://github.com/ANYbotics/grid_map/blob/c4e64e8d703fc668f0d376a9dbf670f54af4889f/grid_map_core/include/grid_map_core/GridMap.hpp)
- [FiltersDemo.cpp](https://github.com/ANYbotics/grid_map/blob/c4e64e8d703fc668f0d376a9dbf670f54af4889f/grid_map_demos/src/FiltersDemo.cpp)
- [filters_demo.launch](https://github.com/ANYbotics/grid_map/blob/c4e64e8d703fc668f0d376a9dbf670f54af4889f/grid_map_demos/launch/filters_demo.launch)
- [档案与版本信息](../../sources/repos/repo-anybotics-grid-map.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
