---
type: entity
status: complete
project_id: repo-ov2slam-ov2slam
updated: '2026-12-10'
tags:
- repo
- github
summary: ov2slam/ov2slam 的独立仓库级详情；ONERA 开源的全在线实时单目/双目视觉 SLAM，集成 LK 光流前端、逆深度局部 BA 与 iBoW-LCD 在线回环检测。
code: https://github.com/ov2slam/ov2slam
repository_owner: ov2slam
original:
- ../../sources/repos/repo-ov2slam-ov2slam.md
sources:
- ../../sources/repos/repo-ov2slam-ov2slam.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# ov2slam 仓库详情 | ov2slam/ov2slam

## 一句话定义

`ov2slam/ov2slam` 是法国航空航天研究院（ONERA）团队开源的全在线实时单目与双目视觉 SLAM 系统（RA-L 2021），通过多线程协同执行光流前端跟踪、局部建图、锚定逆深度光束法平差与无需离线词典的在线回环闭合。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| SLAM | Simultaneous Localization and Mapping | 全在线实时视觉同步定位与建图系统 |
| BA | Bundle Adjustment | 后端优化器采用锚定逆深度参数化（1 自由度/路标）的局部光束法平差 |
| BoW | Bag of Words | 词袋模型；`OV²SLAM` 借助 `iBoW-LCD` 在线构建词袋树而非加载离线词典 |
| CLAHE | Contrast Limited Adaptive Histogram Equalization | `SlamManager` 为特征跟踪器构造的对比度受限自适应直方图均衡化预处理器 |

## 为什么重要

许多经典特征点法 SLAM（如 ORB-SLAM 系列）依赖数兆至数十兆字节的离线预训练 BoW 词典文件，在跨领域新环境或嵌入式部署时启动开销与泛化性受限。`OV²SLAM` 将 Lucas-Kanade 光流跟踪的相机帧率低延迟前端、仅单参数化逆深度路标的 Ceres BA 优化，以及 `iBoW-LCD` 增量式在线词袋回环融合在同一 C++ 多线程框架中，兼顾实时性与通用性。

## 核心机制与资料入口

- **线程与对象拓扑（`src/ov2slam_node.cpp`、`src/ov2slam.cpp`）**：
  - `ov2slam_node` 接收参数文件（`parameters_files/params.yaml`），构建 `SlamParams`、`RosVisualizer` 与 `SlamManager`，启动 `SlamManager::run` 主循环线程以及 `SensorsGrabber::sync_process` 图像同步线程（双目模式下按 15 ms 时间戳容差配对左右目图像，转为 `MONO8` 送入队列）。
  - `SlamManager` 内部协同三大处理单元：`VisualFrontEnd`（以摄像头帧率调用 `visualTracking()` 追踪特征并决定是否生成关键帧）、`Mapper`（接收关键帧 `Keyframe` 并调度三角化、局部地图跟踪与后端）以及基于 `Estimator`（`include/estimator.hpp`、`Optimizer`、`LoopCloser`）的 BA 与回环优化。
- **可选与内置第三方组件（`CMakeLists.txt`）**：内置 `Thirdparty/Sophus`、`Thirdparty/ceres-solver`、`Thirdparty/backward-cpp` 与 `Thirdparty/ibow_lcd`；`CMakeLists.txt` 自动检测 `Thirdparty/ibow_lcd/build/liblcdetector.so` 以启用 `IBOW_LCD` 回环，并通过 `WITH_OPENCV_CONTRIB`（开启用 BRIEF、关闭退回 ORB）和 `opengv` 决定描述子与多视图几何后端。

### 项目流程

```mermaid
flowchart LR
    Sub["ROS 图像话题 + SensorsGrabber (sync_process)"] -->|"MONO8 单目 / 15ms 同步双目"| FE["VisualFrontEnd (LK 光流帧率跟踪)"]
    FE -->|"触发关键帧 Keyframe"| Map["Mapper + MapManager (三角化与局部地图)"]
    Map -->|"addNewKf()"| Est["Estimator + Optimizer (Ceres 逆深度局部 BA)"]
    Est -->|"iBoW-LCD (可选)"| LC["LoopCloser 在线词袋回环与位姿图优化"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Main as "ov2slam_node (main)"
    participant Grab as "SensorsGrabber (sync_process)"
    participant Mgr as "SlamManager (ov2slam.cpp)"
    participant FE as "VisualFrontEnd"
    participant Map as "Mapper / Estimator"

    Main->>Main: cv::FileStorage 读取 params.yaml 初始化 SlamParams
    Main->>Mgr: 构造 SlamManager 并启动 SlamManager::run() 线程
    Main->>Grab: 订阅左右目话题并启动 sync_process() 线程
    Grab->>Mgr: 时间对齐后调用 addNewStereoImages() / addNewMonoImage()
    loop SlamManager::run() 主循环
        Mgr->>Mgr: getNewImage() 取帧并 updateFrame()
        Mgr->>FE: visualTracking(img_left, time) 估计当前相机位姿 Twc
        FE-->>Mgr: 返回是否需要关键帧 is_kf_req
        opt is_kf_req == true
            Mgr->>Map: pmapper_->addNewKf(kf) 入队触发局部 BA 与回环检查
        end
        Mgr->>Mgr: 分离线程执行帧率/关键帧可视化发布
    end
```

*图依据：`CMakeLists.txt`、`src/ov2slam_node.cpp`、`src/ov2slam.cpp` 与 `include/estimator.hpp`。*

## 工程实践

- **编译与架构指令集坑**：`CMakeLists.txt` 默认添加 `-march=native`，若外部 `ceres` 或 `opengv` 编译选项不一致可能引发内存对齐异常（详见 `CMakeLists.txt` 内注释）；若未编译 `opencv_contrib` 模块需将 `WITH_OPENCV_CONTRIB` 设为 `OFF`。
- **ROS 1 vs ROS 2 分支**：当前核对的 `main` 分支基于 ROS 1（Kinetic/Melodic/Noetic 测试说明，`catkin` + `pcl_ros`），README 于 2024 年 4 月备注已新增社区贡献的 `ros2` 分支。
- **自动退出与结果保存**：`SlamManager::run()` 在检测到图像流停止超过 `100 * cam_delay` 且无新图像时会置位 `bexit_required_`，自动通知后台线程终止并调用 `writeResults()` 导出轨迹。

## 局限

- 本页基于固定提交 `72228fb7b0f1` 的构建脚本与核心 C++ 源码静态核对，未在本环境编译 `Thirdparty/`（Sophus / Ceres / iBoW-LCD）及 `ov2slam`，也未运行 ROS bag 轨迹评测。
- 仓库以 GPL-3.0 许可证开源，README 明确提示商业闭源授权需联系 ONERA 或项目作者。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/ov2slam/ov2slam)
- [核对的 README](https://github.com/ov2slam/ov2slam/blob/72228fb7b0f117bcb99ce62d68a046fd5c24052e/README.md)
- [CMakeLists.txt](https://github.com/ov2slam/ov2slam/blob/72228fb7b0f117bcb99ce62d68a046fd5c24052e/CMakeLists.txt)
- [src/ov2slam_node.cpp](https://github.com/ov2slam/ov2slam/blob/72228fb7b0f117bcb99ce62d68a046fd5c24052e/src/ov2slam_node.cpp)
- [src/ov2slam.cpp](https://github.com/ov2slam/ov2slam/blob/72228fb7b0f117bcb99ce62d68a046fd5c24052e/src/ov2slam.cpp)
- [档案与版本信息](../../sources/repos/repo-ov2slam-ov2slam.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
