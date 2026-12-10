---
type: entity
status: complete
project_id: repo-ewenwan-orb-slam2-ssd-semantic
updated: '2026-12-10'
tags:
- repo
- github
summary: Ewenwan/ORB_SLAM2_SSD_Semantic 的独立仓库级详情；在 ORB-SLAM2 上集成 ncnn SSD 检测、动态特征剔除、OctoMap 建图与 3D 语义目标数据库的工程项目。
code: https://github.com/Ewenwan/ORB_SLAM2_SSD_Semantic
repository_owner: Ewenwan
original:
- ../../sources/repos/repo-ewenwan-orb-slam2-ssd-semantic.md
sources:
- ../../sources/repos/repo-ewenwan-orb-slam2-ssd-semantic.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# ORB_SLAM2_SSD_Semantic 仓库详情 | Ewenwan/ORB_SLAM2_SSD_Semantic

## 一句话定义

`Ewenwan/ORB_SLAM2_SSD_Semantic` 是基于 ORB-SLAM2 改造的 C++ 动态语义视觉 SLAM 仓库，将 `ncnn` 轻量化目标检测、光流与多视角几何动点剔除、点云分割融合以及 OctoMap 占用栅格建图集成到 RGB-D 建图与定位流水线中。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| VSLAM | Visual Simultaneous Localization and Mapping | 基于相机图像的同步定位与建图主框架 |
| SSD | Single Shot MultiBox Detector | 仓库采用 MobileNetV2-SSD-Lite 进行 2D 目标检测 |
| RGB-D | Red Green Blue - Depth | 彩色图像与深度图同步输入的相机数据格式 |
| ATE | Absolute Trajectory Error | `tool/evaluate_ate.py` 用于轨迹对比的绝对位姿误差 |

## 为什么重要

经典 ORB-SLAM2 在行人等动态目标进入视野时容易发生跟踪漂移并把动态物体错误写入静态地图。该仓库展示了如何在不依赖高算力 GPU 推理框架的前提下，利用 `ncnn`（CPU 端轻量化推理）与几何/光流一致性检验实现动态语义建图，并把 2D 检测框反投或点云聚类后沉淀为可保存/载入的 OctoMap 与三维目标数据库。

## 核心机制与资料入口

仓库内同时保留基础改版源码（`src/`、`include/`）、完整版工程（`perfect/`）、独立实时定位测试模块（`realtime_dect_loc/`）及轨迹评估脚本（`tool/`）：

1. **并行目标检测线程（`RunDetect`）**：在 `perfect/src/RunDetect.cc` 中，后台线程 `RunDetect::Run()` 通过条件变量 `colorImgUpdated` 等待 `Tracking` 传入的关键帧图像（`insertKFColorImg`），调用基于 `ncnn` 的 `Detector::Run()`（模型为 `mobilenetv2_ssdlite_voc`）并将检测结果 `Object` 写回对应 `KeyFrame::mvObject`。
2. **动态剔除与语义 3D 融合**：`perfect/CMakeLists.txt` 编译 `Flow.cc`（光流动点检测）、`Geometry.cc`（多视角几何一致性）、`Merge2d3d.cc`（深度均值滤波提取 3D 框）与 `MergeSG.cc`（点云分割聚类与 2D 框求交并比），并将聚类后的目标写入 `ObjectDatabase.cc` 与 `pointcloudmapping.cc`（结合 `OctoMap` 概率更新）。
3. **相机入口与独立检测测试**：`perfect/Examples/RGB-D/my_rgbd.cc` 构建 `rgbd_ty` 可执行文件，初始化图漾 RGB-D 相机（`ty_RGBD_init()`）并将彩色/深度帧送入 `ORB_SLAM2::System`；`realtime_dect_loc/src/main.cpp` 则作为独立调试程序，直接把图漾相机点云与 `ncnn` 2D 检测通过 `MergeSG::extract()` 实时绘制为 PCL 3D 包围框。

### 项目流程

```mermaid
flowchart LR
    A["RGB-D 相机 / TUM 数据输入 (my_rgbd.cc)"] --> B["ORB-SLAM2 Tracking 与动点过滤 (Flow / Geometry)"]
    B --> C["关键帧图像送入 RunDetect (ncnn SSD 检测)"]
    C --> D["2D-3D 语义融合 (Merge2d3d / MergeSG)"]
    D --> E["Semantic ObjectDatabase 与 OctoMap 概率更新"]
    B --> F["位姿轨迹输出与 ATE 评估 (evaluate_ate.py)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Main as "rgbd_ty (my_rgbd.cc)"
    participant SLAM as "ORB_SLAM2::System"
    participant Track as "Tracking / 关键帧队列"
    participant Det as "RunDetect (ncnn 线程)"
    participant Map as "PointCloudMapping / OctoMap"

    Main->>Main: "ty_RGBD_init() 初始化图漾相机并启动采集"
    Main->>SLAM: "构造 ORB_SLAM2::System(..., RGBD, true)"
    loop "逐帧采集回调"
        Main->>SLAM: "传入彩色图与深度图触发跟踪"
        SLAM->>Track: "提取 ORB 特征并结合光流/几何过滤动态点"
        Track->>Det: "insertKFColorImg(kf, color) 唤醒检测线程"
        Det->>Det: "mDetector->Run() 执行 MobileNetV2-SSD-Lite 推理"
        Det-->>Track: "将 2D Object 写入 KeyFrame::mvObject"
        Track->>Map: "结合关键帧点云融合 3D 框并更新 OctoMap"
    end
```

> 图依据：`perfect/CMakeLists.txt`、`perfect/Examples/RGB-D/my_rgbd.cc`、`perfect/src/RunDetect.cc` 与 `perfect/src/System.cc`。

## 工程实践

- **构建与默认启用目标**：核对 `perfect/CMakeLists.txt` 可见默认激活的可执行目标为图漾相机的 `rgbd_ty`，而 TUM/EuRoC/KITTI 示例构建段处于注释状态，使用标准数据集运行前需手动取消注释并重新编译。
- **第三方库与硬件耦合**：工程依赖 OpenCV（2.4.3/3.0+）、Eigen3、Pangolin、PCL 1.7、OctoMap、DBoW2、g2o、`ncnn` 以及图漾相机库 `tycam`；仓库根目录包含现成的 `map.bin`、`octomap.ot` 与 `tool/evaluate_ate.py`（支持 Sim3 与 SE3 对齐）。
- **无顶层开源许可证**：仓库根目录与 `perfect/` 均未包含通用 `LICENSE` 文件，底层借鉴 ORB-SLAM2（GPLv3）与多方开源组件，集成前须核查各模块授权边界。

## 局限

本文档仅在固定提交 `6fcbfe3` 完成源码与构建脚本的静态核对，未搭建 OpenCV/PCL/OctoMap/图漾 SDK 环境执行编译，也未在 TUM `fr3/walking` 等动态数据集上复测 README 展示的轨迹曲线或建图耗时。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/Ewenwan/ORB_SLAM2_SSD_Semantic)
- [核对的 README](https://github.com/Ewenwan/ORB_SLAM2_SSD_Semantic/blob/6fcbfe3cb1731f64dff90bf3f4b00cf3b79d89d1/README.md)
- [perfect 构建配置](https://github.com/Ewenwan/ORB_SLAM2_SSD_Semantic/blob/6fcbfe3cb1731f64dff90bf3f4b00cf3b79d89d1/perfect/CMakeLists.txt)
- [目标检测线程 RunDetect.cc](https://github.com/Ewenwan/ORB_SLAM2_SSD_Semantic/blob/6fcbfe3cb1731f64dff90bf3f4b00cf3b79d89d1/perfect/src/RunDetect.cc)
- [RGB-D 主入口 my_rgbd.cc](https://github.com/Ewenwan/ORB_SLAM2_SSD_Semantic/blob/6fcbfe3cb1731f64dff90bf3f4b00cf3b79d89d1/perfect/Examples/RGB-D/my_rgbd.cc)
- [独立检测定位 main.cpp](https://github.com/Ewenwan/ORB_SLAM2_SSD_Semantic/blob/6fcbfe3cb1731f64dff90bf3f4b00cf3b79d89d1/realtime_dect_loc/src/main.cpp)
- [档案与版本信息](../../sources/repos/repo-ewenwan-orb-slam2-ssd-semantic.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
