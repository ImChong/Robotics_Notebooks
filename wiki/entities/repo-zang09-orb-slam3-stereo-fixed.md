---
type: entity
status: complete
project_id: repo-zang09-orb-slam3-stereo-fixed
updated: '2026-12-10'
tags:
- repo
- github
summary: zang09/ORB-SLAM3-STEREO-FIXED 的仓库级技术档案；面向 Ubuntu 20.04 / OpenCV 4.2 / C++14 的 ORB-SLAM3 分支，修复已校正双目模式启动异常。
code: https://github.com/zang09/ORB-SLAM3-STEREO-FIXED
repository_owner: zang09
original:
- ../../sources/repos/repo-zang09-orb-slam3-stereo-fixed.md
sources:
- ../../sources/repos/repo-zang09-orb-slam3-stereo-fixed.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# ORB-SLAM3-STEREO-FIXED 仓库详情 | zang09/ORB-SLAM3-STEREO-FIXED

## 一句话定义

`zang09/ORB-SLAM3-STEREO-FIXED` 是视觉与视觉-惯性 SLAM 框架 `ORB_SLAM3` 的兼容性修复分支，将构建标准升级为 C++14、适配 Ubuntu 20.04（OpenCV 4.2.0 + ROS 2 Foxy），并修复了已校正双目（Rectified Stereo）模式启动异常的问题。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| SLAM | Simultaneous Localization and Mapping | 同步定位与建图，仓库支持单目、双目、RGB-D 及其 IMU 紧耦合模式 |
| ORB | Oriented FAST and Rotated BRIEF | 图像局部角点检测与二进制描述子，构成前端跟踪与 DBoW2 词袋重定位基础 |
| ATE | Absolute Trajectory Error | 绝对轨迹误差，仓内 `evaluation/evaluate_ate_scale.py` 用于计算对齐后轨迹精度 |

## 为什么重要

原版 `UZ-SLAMLab/ORB_SLAM3` 基于早期 Ubuntu 16.04/18.04 与 C++11/OpenCV 3 工具链开发，在 Ubuntu 20.04 + OpenCV 4.2+ 或 ROS 2 Foxy 环境下常出现标准库/Pangolin/Sophus 编译报错以及部分双目已校正相机配置启动崩溃问题。该分支保留了 ORB-SLAM3 完整核心库与 `Examples/`/`Examples_old/` 接口，为需要直接运行双目或双目惯性 SLAM 的开发者提供了轻量迁移入口。

## 核心机制与资料入口

根据 `README.md`、`build.sh`、`CMakeLists.txt` 与 `Examples/Stereo/stereo_euroc.cc`，系统结构与构建运行流程如下：
1. **依赖与构建体系（`build.sh` & `CMakeLists.txt`）**：`build.sh` 依次进入 `Thirdparty/DBoW2`、`Thirdparty/g2o`、`Thirdparty/Sophus` 编译内置第三方库并解压 `Vocabulary/ORBvoc.txt.tar.gz`，随后构建主目标 `lib/libORB_SLAM3.so`（启用 `-std=c++14` 与 `-DCOMPILEDWITHC14`，链接 OpenCV >= 4.2、Eigen3 >= 3.1.0、Pangolin、Boost serialization 与 OpenSSL crypto，若检测到 `librealsense2` 则同步构建 RealSense T265/D435i 示例）。
2. **核心 SLAM 流水线（`ORB_SLAM3::System`）**：以双目测试程序 `Examples/Stereo/stereo_euroc.cc` 为例，主函数读取左/右目图像路径与时间戳后初始化 `ORB_SLAM3::System SLAM(voc, settings, ORB_SLAM3::System::STEREO, true)`（内部拉起 Tracking、LocalMapping、LoopClosing 等多线程），在主循环逐帧调用 `SLAM.TrackStereo(imLeft, imRight, tframe, ...)` 完成立体匹配与位姿跟踪，结束时通过 `SLAM.Shutdown()` 与 `SaveTrajectoryEuRoC` / `SaveKeyFrameTrajectoryEuRoC` 导出轨迹文件，供 `evaluation/evaluate_ate_scale.py` 评估误差。

### 项目流程

```mermaid
flowchart LR
    Third["编译 Thirdparty (DBoW2 / g2o / Sophus)"] --> Voc["解压词袋 ORBvoc.txt"]
    Voc --> Lib["CMake 编译 libORB_SLAM3.so (C++14 + OpenCV 4.2 + Pangolin)"]
    Lib --> Exes["生成 Examples 与 Examples_old 可执行程序"]
    Exes --> Run["加载 YAML 相机参数与图像序列运行 TrackStereo"]
    Run --> Eval["导出 EuRoC 轨迹并用 evaluate_ate_scale.py 评测"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Main as "示例主程序 (Examples/Stereo/stereo_euroc.cc)"
    participant Sys as "SLAM 系统 (ORB_SLAM3::System)"
    participant Eval as "评测脚本 (evaluate_ate_scale.py)"

    Main->>Main: "LoadImages 解析左右目图像路径与时间戳"
    Main->>Sys: "构造 System(voc, settings, System::STEREO, true) 并启动线程"
    loop "逐序列与逐帧图像遍历"
        Main->>Main: "cv::imread 读取 imLeft 与 imRight"
        Main->>Sys: "调用 SLAM.TrackStereo(imLeft, imRight, tframe)"
        Sys-->>Main: "返回当前帧估计位姿并按帧间间隔同步"
    end
    Main->>Sys: "调用 SLAM.Shutdown() 停止全部后端线程"
    Main->>Sys: "SaveTrajectoryEuRoC / SaveKeyFrameTrajectoryEuRoC 写出轨迹"
    Main->>Eval: "可选将估计轨迹与真值对比计算尺度与 ATE"
```

图依据：基于提交 `f8ac791` 下的 `README.md`、`build.sh`、`CMakeLists.txt`、`Examples/Stereo/stereo_euroc.cc` 与 `evaluation/evaluate_ate_scale.py` 整理。

## 工程实践

- **系统与编译前提**：README 标注已测试于 Ubuntu 20.04 + OpenCV 4.2.0 + ROS 2 Foxy 环境；编译前需自行安装 Pangolin、Eigen3、OpenCV 4.2+ 与 Boost serialization 等原版 ORB-SLAM3 依赖，再运行 `chmod +x build.sh && ./build.sh`。
- **本地环境调优**：`CMakeLists.txt` 默认设置 `-march=native` 与 `-O3` 优化，并在 `build.sh` 末尾写死 `make -j4`；在内存受限容器或虚拟机下编译时建议先调低并行线程数以避免 OOM。
- **双目与 RealSense 支持**：当系统装有 `realsense2` 时，`CMakeLists.txt` 会自动开启 `stereo_realsense_t265_old`、`stereo_realsense_D435i_old` 等硬件直采示例的构建。

## 局限

- 本页是对固定提交 `f8ac79153b103dd44f7ea3cf2a1a4aea10b18483` 的静态源码与构建脚本核对，未配置 OpenCV 4.2 / Pangolin 环境、执行 `./build.sh` 编译或回放 EuRoC 双目序列。
- 仓库采用 `GPL-3.0` 开源协议（随仓 `LICENSE` 及源码文件头声明，内置 `Sophus` 为 MIT 协议），商用闭源集成受 GPLv3 传染性约束。
- 仓内仅包含 C++ 核心库与独立文件/RealSense 示例入口，若需在 ROS 2 Foxy 话题流中实时订阅图像并发布位姿，需自行搭配外部 ROS 2 wrapper 节点封装 `ORB_SLAM3::System`。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/zang09/ORB-SLAM3-STEREO-FIXED)
- [核对的 README](https://github.com/zang09/ORB-SLAM3-STEREO-FIXED/blob/f8ac79153b103dd44f7ea3cf2a1a4aea10b18483/README.md)
- [构建脚本 build.sh](https://github.com/zang09/ORB-SLAM3-STEREO-FIXED/blob/f8ac79153b103dd44f7ea3cf2a1a4aea10b18483/build.sh)
- [双目 EuRoC 示例 stereo_euroc.cc](https://github.com/zang09/ORB-SLAM3-STEREO-FIXED/blob/f8ac79153b103dd44f7ea3cf2a1a4aea10b18483/Examples/Stereo/stereo_euroc.cc)
- [档案与版本信息](../../sources/repos/repo-zang09-orb-slam3-stereo-fixed.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
