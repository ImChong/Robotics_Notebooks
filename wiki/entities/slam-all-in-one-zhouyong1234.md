---
type: entity
project_id: zhouyong1234-slam-all-in-one
project: https://github.com/zhouyong1234/SLAM-All-In-One
tags: [slam, sensor-fusion, lidar, vio, learning-resources]
status: complete
updated: 2026-12-10
summary: "SLAM-All-In-One 汇集中文笔记、公式推导与多个开源算法快照。适合按定位、建图与 VIO 找参考，不是统一的可部署 SLAM 软件。"
original:
  - ../../sources/repos/slam-all-in-one-zhouyong1234.md
sources:
  - ../../sources/repos/slam-all-in-one-zhouyong1234.md
related:
  - ../methods/lidar-odometry-fusion.md
  - ../methods/visual-line-matching-localization.md
  - ../concepts/state-estimation.md
  - ./open-vins.md
---

# SLAM-All-In-One：中文 SLAM 笔记、推导与源码索引 | SLAM Notes and Code Collection

## 一句话定义

一份按主题归类的学习资料汇编。可顺着笔记定位到示例代码，但各算法快照有自己的版本、依赖与用途。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
| --- | --- | --- |
| SLAM | Simultaneous Localization and Mapping | 同时估计运动并构建地图 |
| VIO | Visual-Inertial Odometry | 使用视觉和惯性信号估计相对运动 |
| MSCKF | Multi-State Constraint Kalman Filter | 用多帧观测约束辅助滤波式状态估计 |
| GICP | Generalized Iterative Closest Point | 对两份点云做局部配准 |

## 为什么重要

读推导和找实现通常要来回切换。用汇编可先定位代码与笔记，再到项目上游核实传感器接口、数据集和许可，避免从旧快照推断最新部署方式。

## 核心原理

- **先分清任务：** [LiDAR 里程计融合](../methods/lidar-odometry-fusion.md) 与在线建图会更新状态或地图；已有地图上的 [视觉线匹配定位](../methods/visual-line-matching-localization.md) 则依赖先验地图，误差口径不同。
- **按传感器读代码：** 多帧相机与 IMU 看 MSCKF/VIO；LiDAR 与 IMU 看已有 [FAST-LIO](./fast-lio.md) 节点并反查注释。只比较两个点云看配准工具，不把两个文件的配准结果叫作 SLAM 精度。
- **读推导时记约定：** 先固定时间戳、外参方向、重力符号和四元数表示，再对照残差与雅可比。

```mermaid
flowchart LR
    Q["明确是配准、里程计、建图还是地图定位"] --> N["读笔记与推导"]
    Q --> C["选一个对应源码子目录"]
    C --> U["核对上游版本、依赖和许可"]
    N --> V["对照代码核验坐标与时间约定"]
    U --> V
```

## 源码运行时序图

只描绘汇编中 `fast_gicp/src/align.cpp` 的已核对离线示例，不代表整个仓库的统一入口。

```mermaid
sequenceDiagram
    autonumber
    participant Main as gicp_align
    participant PCL as PCL 文件及滤波模块
    participant Reg as 所选配准算法
    Main->>PCL: 读取目标和源 PCD
    PCL-->>Main: 两份点云
    Main->>Main: 去除近零点
    Main->>PCL: 分别做体素降采样
    PCL-->>Main: 滤波点云
    Main->>Reg: 设置目标与源，再做配准
    Reg-->>Main: 对齐结果与适应度
    Main->>Main: 输出单次与重复计时
```

## 工程实践

优先使用上游可追踪版本做编译或回放；读跨包样例时单独记录工作空间、ROS 版本与数据。仓库根不是可构建产品，本次未编译或测试机器人。

## 局限与风险

根目录未提供统一 LICENSE，子包许可逐项核对。11,006 个文件含注释、图像、第三方副本及构建产物，不代表同等数量的可复现模块或研究成果。

## 关联页面

- [状态估计](../concepts/state-estimation.md) · [LiDAR 里程计融合](../methods/lidar-odometry-fusion.md)
- [视觉线匹配定位](../methods/visual-line-matching-localization.md) · [OpenVINS](./open-vins.md)

## 参考来源

- [固定提交、目录和子包核验归档](../../sources/repos/slam-all-in-one-zhouyong1234.md)

## 推荐继续阅读

- [原始汇编](https://github.com/zhouyong1234/SLAM-All-In-One) · [fast_gicp 上游实现](https://github.com/koide3/fast_gicp)
