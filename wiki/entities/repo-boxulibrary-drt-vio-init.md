---
type: entity
status: complete
project_id: repo-boxulibrary-drt-vio-init
updated: '2026-12-10'
tags:
- repo
- github
summary: boxuLibrary/drt-vio-init 的仓库级技术解析；记录其 CVPR 2023 旋转-平移解耦 VIO 初始化算法（drtTightly / drtLoosely）的 CMake 架构与 EuRoC 评测入口。
code: https://github.com/boxuLibrary/drt-vio-init
repository_owner: boxuLibrary
original:
- ../../sources/repos/repo-boxulibrary-drt-vio-init.md
sources:
- ../../sources/repos/repo-boxulibrary-drt-vio-init.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# drt-vio-init 仓库详情 | boxuLibrary/drt-vio-init

## 一句话定义

`boxuLibrary/drt-vio-init` 是 CVPR 2023 视觉-惯性初始化论文的官方 C++ 开源实现，通过旋转与平移解耦求解在无须重建 3D 点云的条件下完成单目相机与 IMU 的紧/松耦合初始化。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| VIO | Visual-Inertial Odometry | 视觉-惯性里程计，依赖相机图像与 IMU 数据联合估计状态 |
| DRT | Decoupled Rotation and Translation | 本项目提出的核心初始化思路：解耦旋转与平移求解以降低计算量并提升稳定性 |
| IMU | Inertial Measurement Unit | 提供陀螺仪角速度与加速度计比力测量的惯性传感器 |
| SfM | Structure from Motion | 传统松耦合初始化中容易退化且计算开销较高的运动恢复结构步骤 |

## 为什么重要

在单目视觉-惯性系统中，传统松耦合方法受限于纯视觉 SfM 的尺度模糊与退化问题，而常见紧耦合闭式解往往忽略陀螺仪零偏（gyroscope bias）导致精度下降，且二者通常需要同步三角化 3D 点云带来较高计算开销。`drt-vio-init` 提供了可复现的松耦合（`drtLooselyCoupled`）与紧耦合（`drtTightlyCoupled`）两种解耦初始化实现及完整的 EuRoC 滑动窗口评测基准，便于研究者直接横向对比初始化速度、重力方向与尺度恢复误差。

## 核心机制与资料入口

根据 `CMakeLists.txt`、`app/main.cpp` 及 `include/initMethod/` 头文件，工程结构与核心机制如下：

1. **双库 + 评测可执行文件构建（`CMakeLists.txt`）**：先编译 `camera_model` 动态库（支持 Pinhole、Cata、Equidistant、Scaramuzza 等 CamOdoCal 相机模型），再编译核心库 `MyVio`（包含 `FeatureTracker`、`IMUPreintegrated`、`drtVioInit`、`drtLooselyCoupled`、`drtTightlyCoupled` 与 Ceres 因子 `imuIntegFactor`），最终链接生成 `./run_euroc`。
2. **解耦初始化算法接口（`drtLooselyCoupled.h` & `drtTightlyCoupled.h`）**：两者均继承基类 `DRT::drtVioInit` 并覆写 `process()`。松耦合版本进一步提供 `build_LTL()`、`solve_LTL()`、`identify_sign()`（特征向量符号消歧）与 `linearAlignment()` 等线性对齐步骤；紧耦合版本直接联合求解并共享基帧选择接口 `select_base_views()`。
3. **EuRoC 滑窗评测流程（`app/main.cpp`）**：程序接受 `./run_euroc <codeType> <dataType>` 两个参数，读取 `../config/euroc.yaml` 初始化 `EurocIO` 与 `FeatureTracker`。主循环每隔 10 帧截取长度为 100 帧的候选区段，利用 `addFeatureCheckParallax` 筛选出 10 个视差达标的关键帧，同时对两帧间的陀螺仪/加速度计数据做线性插值并调用 `imu_preint.integrate_new_measurement(...)` 完成 IMU 预积分。当 `checkAccError()` 校验加速度激励充足后调用 `pDrtVioInit->process()`，随后通过 `Eigen::umeyama` 对齐真值轨迹并统计尺度误差、位置/旋转 RMSE、重力夹角与陀螺仪零偏误差。

### 项目流程

```mermaid
flowchart LR
    A["../config/euroc.yaml 与 EuRoC 数据集"] --> B["FeatureTracker 光流跟踪与去畸变"]
    B --> C["addFeatureCheckParallax 选出 10 个关键帧"]
    C --> D["IMUPreintegrated 帧间线性插值与预积分"]
    D --> E{"checkAccError() 激励检查"}
    E -- "通过" --> F["drtTightlyCoupled / drtLooselyCoupled::process()"]
    F --> G["Eigen::umeyama 对齐真值并输出误差至 ../result/"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Main as "run_euroc (app/main.cpp)"
    participant IO as "struct_vio::EurocIO"
    participant FT as "FeatureTracker"
    participant Pre as "vio::IMUPreintegrated"
    participant Init as "DRT::drtVioInit (Tightly / Loosely)"

    Main->>IO: read("../config/euroc.yaml") 加载图像与 IMU/真值序列
    Main->>FT: readIntrinsicParameter("../config/euroc.yaml")
    loop 按步长 10 遍历数据集窗口
        Main->>Init: 实例化 drtTightlyCoupled 或 drtLooselyCoupled
        loop 抽取最多 100 帧直至凑满 10 个关键帧
            Main->>FT: readImage(img, t) 与 updateID()
            Main->>Init: addFeatureCheckParallax(cur_img_t_s, image, 0.0)
            Main->>Pre: integrate_new_measurement(gyro, acc, dt)
            Main->>Init: addImuMeasure(imu_preint)
        end
        Main->>Init: checkAccError() 检查激励
        Main->>Init: process() 执行解耦初始化
        Init-->>Main: 输出估计 rotation / position / velocity / gravity / biasg
        Main->>Main: Eigen::umeyama() 对齐真值并写入 ../result/<codeType>_<dataType>.txt
    end
```

图依据：`app/main.cpp`、`include/initMethod/drtLooselyCoupled.h` 与 `include/initMethod/drtTightlyCoupled.h`。

## 工程实践

- **依赖版本与构建路径**：README 指定 Ubuntu 16.04/18.04 环境与 Eigen 3.3.7、OpenCV 3.4.9、Boost 1.58.0、Ceres 1.14.0（需 `sudo make install`）、TBB、Glog、Gflags、Pangolin 以及仓库内置 `thirdparty/Sophus`。注意 `app/main.cpp` 中硬编码了相对路径 `../config/euroc.yaml` 与 `../result/`，应在 `build/` 目录下执行 `./run_euroc drtTightly <name>`（或 `drtLoosely`）并确保结果目录已创建。
- **对比基线状态**：README 中列出的 OpenVINS、VINS-Mono 与 ORB-SLAM3 改进版初始化对比实现目前仍标为 `preparing`，当前版本实际释放了 `drtTightly` 与 `drtLoosely`。

## 局限

- 本页是对固定提交 `fb0ac8d` 的静态源码与文档核对，未在本地配置 Ceres/Pangolin 环境编译运行 `run_euroc`，也未在 EuRoC 数据集上实测论文报告的数值指标。
- 仓库采用 `GPLv3`（`LICENSE` 文件为 GPL-3.0）开源协议，商业闭源集成需注意强传染性条款约束。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/boxuLibrary/drt-vio-init)
- [核对的 README](https://github.com/boxuLibrary/drt-vio-init/blob/fb0ac8d3fc4d9f683888565882838b6f1c330435/README.md)
- [app/main.cpp](https://github.com/boxuLibrary/drt-vio-init/blob/fb0ac8d3fc4d9f683888565882838b6f1c330435/app/main.cpp)
- [CMakeLists.txt](https://github.com/boxuLibrary/drt-vio-init/blob/fb0ac8d3fc4d9f683888565882838b6f1c330435/CMakeLists.txt)
- [drtLooselyCoupled.h](https://github.com/boxuLibrary/drt-vio-init/blob/fb0ac8d3fc4d9f683888565882838b6f1c330435/include/initMethod/drtLooselyCoupled.h)
- [档案与版本信息](../../sources/repos/repo-boxulibrary-drt-vio-init.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
