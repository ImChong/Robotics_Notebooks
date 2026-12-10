---
type: entity
status: complete
project_id: repo-byangw-pct-planner
updated: '2026-12-10'
tags:
- repo
- github
summary: byangw/PCT_planner 的仓库级技术档案；基于点云断层扫描（Point Cloud Tomography）的多层三维结构全局导航规划器实现（TMECH 2024）。
code: https://github.com/byangw/PCT_planner
repository_owner: byangw
original:
- ../../sources/repos/repo-byangw-pct-planner.md
sources:
- ../../sources/repos/repo-byangw-pct-planner.md
related:
- ../methods/robot-navigation-workflow.md
- ../methods/robot-state-estimation-workflow.md
---

# PCT_planner 仓库详情 | byangw/PCT_planner

## 一句话定义

`byangw/PCT_planner` 是基于点云断层扫描（Point Cloud Tomography）的地面机器人三维多层结构全局导航规划框架，为 TMECH 2024 论文的官方开源实现。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| PCT | Point Cloud Tomography | 点云断层扫描，将 3D 点云按高度切分为多层可通行性与高程栅格切片 |
| PCD | Point Cloud Data | 点云文件格式，作为 `tomography.py` 建图阶段的输入地图数据 |
| GTSAM | Georgia Tech Smoothing and Mapping | 因子图优化库（随仓附带 4.1.1），用于规划模块中的轨迹优化求解 |
| ROS | Robot Operating System | 本仓库使用 ROS Noetic 发布 Tomogram 点云层与规划路径消息 |

## 为什么重要

地面机器人（如足式或轮式平台）在多层建筑、螺旋立交或楼梯/坡道交错环境中导航时，传统 2.5D 高程图无法表达立交桥上下重叠或悬空结构，而直接做全三维体素搜索与优化计算代价高。`PCT_planner` 将 3D 点云压缩为多层对齐的 2D 切片（tomogram）并在层间识别上下切换门户（gateway），兼顾多层拓扑连通性与实时轨迹优化效率。

## 核心机制与资料入口

代码明确拆分为离线/半离线建图与在线规划两大模块：
1. **点云断层扫描模块（`tomography/`）**：`tomography/scripts/tomography.py` 读取 `rsc/pcd/` 下的 `.pcd` 文件与场景参数（`SceneSpiral`、`SceneBuilding`、`ScenePlaza`，含分辨率 `0.10`、层高间隔 `slice_dh=0.5`、最大坡度/台阶限制等），调用 `Tomogram` 与 CuPy 加速计算各切片的可通行代价 `trav`、梯度 `trav_gx`/`trav_gy`、地面高程 `elev_g` 与顶棚高程 `elev_c`，发布至 `/layer_G_*`、`/layer_C_*`、`/tomogram` 话题并导出 `.pickle` 文件至 `rsc/tomogram/`。
2. **三维分层规划模块（`planner/`）**：`planner/build.sh` 将 C++ 源码编译为 `a_star`、`traj_opt`、`ele_planner`、`py_map_manager` 四个 pybind11 扩展及 `libcommon_smoothing.so`。Python 封装 `TomogramPlanner`（`planner/scripts/planner_wrapper.py`）载入 `.pickle` 断层图后，依据相邻层代价跳变与高程差自动计算上下层 gateway，调用底层 C++ 规划器规划并优化 3D 轨迹，再由 `planner/scripts/plan.py` 作为 ROS 节点 `pct_planner` 发布 `/pct_path`（`nav_msgs/Path`）。

### 项目流程

```mermaid
flowchart LR
    PCD["三维点云 (.pcd)"] --> Tomo["断层构建 (tomography.py + CuPy)"]
    Tomo --> Pickle["多层 Tomogram (.pickle)"]
    Tomo --> RViz1["ROS 切片可视化 (/layer_G_*, /tomogram)"]
    Pickle --> Wrapper["TomogramPlanner (planner_wrapper.py)"]
    Wrapper --> Gateway["计算层间 Gateway 与初始化 C++ 规划器"]
    Gateway --> Cpp["pybind11 模块 (a_star / ele_planner / traj_opt)"]
    Cpp --> PlanNode["ROS 节点 pct_planner (plan.py)"]
    PlanNode --> PathOut["发布三维路径 (/pct_path)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Tomo as "断层脚本 (tomography/scripts/tomography.py)"
    participant Store as "本地存储 (rsc/tomogram/*.pickle)"
    participant Node as "规划节点 (planner/scripts/plan.py)"
    participant Wrap as "封装类 (TomogramPlanner / planner_wrapper.py)"
    participant Cpp as "C++ 扩展 (ele_planner / a_star / traj_opt)"

    Tomo->>Tomo: "loadPCD 读取场景点云并计算多层 trav/elev"
    Tomo->>Store: "保存 Tomogram 字典到 rsc/tomogram/"
    Node->>Wrap: "实例化 TomogramPlanner(cfg) 并调用 loadTomogram(tomo_file)"
    Wrap->>Store: "反序列化 .pickle 读取分辨率、切片数与高程数组"
    Wrap->>Cpp: "initPlanner 计算 gateway_up/dn 并初始化 C++ 规划器"
    Node->>Wrap: "调用 planner.plan(start_pos, end_pos)"
    Wrap->>Cpp: "执行多层 A* 搜索与轨迹优化"
    Cpp-->>Node: "返回 traj_3d 并发布 nav_msgs/Path 到 /pct_path"
```

图依据：基于提交 `35cd73f` 下的 `tomography/scripts/tomography.py`、`planner/scripts/planner_wrapper.py`、`planner/scripts/plan.py` 与 `planner/build.sh` 整理。

## 工程实践

- **环境与编译步骤**：官方要求 Ubuntu >= 20.04、ROS Noetic、CUDA >= 11.7、CuPy 与 Open3D；无需单独编译 `tomography/`，仅需进入 `planner/` 依次运行 `./build_thirdparty.sh`（编译随仓 GTSAM 4.1.1 等依赖）与 `./build.sh`。
- **动态库路径配置**：运行 `planner/scripts/plan.py` 前需将 `planner/lib/3rdparty/gtsam-4.1.1/install/lib`（及 `planner/lib/build/src/common/smoothing`）加入 `LD_LIBRARY_PATH`，否则 Python 加载 pybind11 `.so` 扩展会失败。
- **示例数据与可视化**：`Spiral` 场景需先按 README 指示从 `3D2M-planner` 下载 `spiral0.3_2.pcd`，其余场景点云解压自 `rsc/pcd/pcd_files.zip`；运行前需启动 `roscore` 并加载 `rsc/rviz/pct_ros.rviz`。

## 局限

- 本页是对固定提交 `35cd73fd82bcd51bc538429294af7646b2a09815` 的静态源码与文档核对，未实际编译 C++ 规划库或在 ROS Noetic + CUDA 环境下运行测试。
- 规划器依赖离线预构建的静态点云 Tomogram（`.pickle`），源码入口 `plan.py` 默认使用固定场景起终点坐标，接入实机动态障碍物避障需结合局部规划器与定位系统扩展。
- 项目采用 `GPL-2.0` 开源协议（README 声明商业使用需单独联系作者），对闭源商业集成存在传染性约束。

## 关联页面

- [robot-navigation-workflow](../methods/robot-navigation-workflow.md)
- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/byangw/PCT_planner)
- [核对的 README](https://github.com/byangw/PCT_planner/blob/35cd73fd82bcd51bc538429294af7646b2a09815/README.md)
- [断层生成入口 tomography.py](https://github.com/byangw/PCT_planner/blob/35cd73fd82bcd51bc538429294af7646b2a09815/tomography/scripts/tomography.py)
- [规划封装 planner_wrapper.py](https://github.com/byangw/PCT_planner/blob/35cd73fd82bcd51bc538429294af7646b2a09815/planner/scripts/planner_wrapper.py)
- [档案与版本信息](../../sources/repos/repo-byangw-pct-planner.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
