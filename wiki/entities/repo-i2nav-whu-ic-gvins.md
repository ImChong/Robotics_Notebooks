---
type: entity
status: complete
project_id: repo-i2nav-whu-ic-gvins
updated: '2026-12-10'
tags:
- repo
- github
summary: i2Nav-WHU/IC-GVINS 的独立仓库级详情；以惯导为中心的 GNSS-视觉-惯性紧耦合因子图导航系统（IEEE RA-L 2022）。
code: https://github.com/i2Nav-WHU/IC-GVINS
repository_owner: i2Nav-WHU
original:
- ../../sources/repos/repo-i2nav-whu-ic-gvins.md
sources:
- ../../sources/repos/repo-i2nav-whu-ic-gvins.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# IC-GVINS 仓库详情 | i2Nav-WHU/IC-GVINS

## 一句话定义

`i2Nav-WHU/IC-GVINS` 是武汉大学 i2Nav 课题组开源的实时 GNSS-视觉-惯性紧耦合导航系统（对应 IEEE RA-L 2022 论文），在统一世界坐标系与因子图优化框架下实现以惯性导航（INS）为中心的特征辅助跟踪与多传感器融合。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| INS | Inertial Navigation System | 主导高频状态递推并辅助视觉跟踪与三角化的惯导核心 |
| GNSS | Global Navigation Satellite System | 提供全局位置基准与初始化的全球卫星导航系统观测 |
| IMU | Inertial Measurement Unit | 输出前-右-下（FRD）格式比力与角速度的惯性测量单元 |
| GVINS | GNSS-Visual-Inertial Navigation System | 紧耦合融合 GNSS、相机与 IMU 的定位估计系统 |

## 为什么重要

在城市峡谷、高动态运动或局部视觉退化场景中，纯视觉惯性里程计容易产生尺度与全局漂移，而单独 GNSS 在遮挡下无法连续输出姿态。IC-GVINS 将包含地球自转补偿的 INS 预积分置于核心地位，利用精准惯导信息辅助特征跟踪与路标点三角化，并借助 GNSS 辅助初始化在统一地球/世界参考系下执行滑窗非线性优化。

## 核心机制与资料入口

仓库结构围绕 `ic_gvins/` ROS 功能包与 `config/` YAML 配置组织：

1. **ROS 接口与时间对齐（`ic_gvins/ROS/fusion_ros.cc`、`ic_gvins/launch/ic_gvins.launch`）**：节点 `ic_gvins_ros` 启动 `FusionROS` 与状态监控线程 `checkStateThread`，通过 `ic_gvins.launch` 配置 `/imu0`、`/gnss0`、`/cam0` 话题及 `configfile`（如 `config/gvins.yaml`），并将 ROS Unix 时间戳通过 `GpsTime::unix2gps` 统一转换为 GPS 周秒后缓存入队。
2. **INS 中心预积分与视觉跟踪（`ic_gvins/ic_gvins/preintegration/`、`tracking/`）**：支持常规与考虑地球自转补偿（`preintegration_earth`、`preintegration_earth_odo`）的 IMU 预积分模型，结合 `tracking/` 模块中的特征跟踪、关键帧与路标点管理实现惯导辅助视觉前端。
3. **因子图融合与轨迹输出（`ic_gvins/ic_gvins/ic_gvins.cc`、`factors/`）**：`GVINS` 类整合 `gnss_factor`、`reprojection_factor`、`preintegration_factor` 与 `marginalization_factor` 构建 Ceres 优化问题，并将轨迹写入配置目录 `outputpath` 及发布至 RViz（`config/visualization.rviz`）。

### 项目流程

```mermaid
flowchart LR
    A["ROS 话题 (/imu0, /gnss0, /cam0)"] --> B["FusionROS 时间转换 (Unix -> GPS 周秒)"]
    B --> C["GNSS 辅助初始化与 INS 预积分 (含地球自转补偿)"]
    C --> D["INS 辅助视觉特征跟踪与三角化 (tracking)"]
    D --> E["Ceres 因子图紧耦合优化与边缘化 (GVINS)"]
    E --> F["位姿轨迹输出 (TUM 格式) 与 RViz 可视化"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Main as "ic_gvins_ros (main)"
    participant ROS as "FusionROS"
    participant Engine as "GVINS"
    participant Track as "Tracking / Preintegration"
    participant Ceres as "Ceres 因子图优化"

    Main->>ROS: "创建 FusionROS 并启动 checkStateThread 与 run()"
    ROS->>ROS: "加载 gvins.yaml 并创建 outputpath 输出目录"
    ROS->>Engine: "实例化 GVINS(configfile, outputpath, drawer)"
    loop "传感器消息回调"
        ROS->>ROS: "GpsTime::unix2gps() 转换图像与传感器时间戳"
        ROS->>Engine: "调用 addNewFrame(frame) 等接口送入缓冲观测"
        Engine->>Track: "执行地球自转补偿预积分与 INS 辅助特征跟踪"
        Engine->>Ceres: "联合 GNSS、视觉重投影与边缘化因子求解"
    end
```

> 图依据：`ic_gvins/ROS/fusion_ros.cc`、`ic_gvins/ic_gvins/ic_gvins.cc` 与 `ic_gvins/launch/ic_gvins.launch`。

## 工程实践

- **系统与编译器要求**：README 推荐 Ubuntu 18.04（ROS Melodic）或 Ubuntu 20.04（ROS Noetic），编译器需 `gcc >= 8.0` 或 `clang >= 6.0`，并依赖 Ceres Solver 2.0.0/2.1.0、Eigen (>= 3.3.7)、TBB、glog (>= 0.4.0)、OpenCV (>= 3.2.0) 与 `yaml-cpp`。
- **IMU 坐标系约定**：README 明确要求自采数据集的 IMU 数据必须为**前-右-下（FRD）**约定，且 GNSS、相机与 IMU 需已完成时间同步。
- **内置数据集与评测方式**：README 给出 Complex Urban（`urban38`/`urban39`）与自采 `IC-GVINS Robot Dataset`（`campus`/`building`）的网盘入口，并配合 `evo` 与 `i2Nav-WHU/evaluate_odometry` 评估 TUM 格式轨迹；`scripts/` 目录另含外参、跟踪与统计绘图脚本。
- **GPL-3.0 协议**：代码以 GPL-3.0 开源，README 注明商业使用需另行联系作者团队。

## 局限

本文档仅在固定提交 `644eed9` 完成 ROS 接口、C++ 核心类与启动配置的静态核对，未执行 `catkin_make` 编译、Ceres 优化求解或 `urban38`/`campus` 数据包回放实验；真实车载或无人平台运行结果受传感器同步精度、外参标定及 GNSS 遮挡条件影响。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/i2Nav-WHU/IC-GVINS)
- [核对的 README](https://github.com/i2Nav-WHU/IC-GVINS/blob/644eed9e02c1239d6788f5b19123559735ca1b9e/README.md)
- [ROS 节点入口 fusion_ros.cc](https://github.com/i2Nav-WHU/IC-GVINS/blob/644eed9e02c1239d6788f5b19123559735ca1b9e/ic_gvins/ROS/fusion_ros.cc)
- [核心融合引擎 ic_gvins.cc](https://github.com/i2Nav-WHU/IC-GVINS/blob/644eed9e02c1239d6788f5b19123559735ca1b9e/ic_gvins/ic_gvins/ic_gvins.cc)
- [启动文件 ic_gvins.launch](https://github.com/i2Nav-WHU/IC-GVINS/blob/644eed9e02c1239d6788f5b19123559735ca1b9e/ic_gvins/launch/ic_gvins.launch)
- [档案与版本信息](../../sources/repos/repo-i2nav-whu-ic-gvins.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
