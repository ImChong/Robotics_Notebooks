---
type: entity
status: complete
project_id: repo-endlessloops-orb-slam3-ros2
updated: '2026-12-10'
tags:
- repo
- github
summary: EndlessLoops/ORB_SLAM3_ROS2 的独立仓库级详情；面向 ROS 2 Foxy/Humble 的 ORB-SLAM3 C++ 封装节点包（支持 mono/stereo/rgbd/stereo-inertial）。
code: https://github.com/EndlessLoops/ORB_SLAM3_ROS2
repository_owner: EndlessLoops
original:
- ../../sources/repos/repo-endlessloops-orb-slam3-ros2.md
sources:
- ../../sources/repos/repo-endlessloops-orb-slam3-ros2.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# ORB_SLAM3_ROS2 仓库详情 | EndlessLoops/ORB_SLAM3_ROS2

## 一句话定义

`EndlessLoops/ORB_SLAM3_ROS2` 是基于 `zang09/ORB_SLAM3_ROS2` 的独立 ROS 2 封装仓库，提供 `mono`、`rgbd`、`stereo` 与 `stereo-inertial` 四个 C++ 节点以在 ROS 2 Foxy/Humble 环境下调用外部预编译的 ORB-SLAM3 库。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| ORB | Oriented FAST and Rotated BRIEF | ORB-SLAM3 所依赖的二值视觉特征提取与描述子 |
| SLAM | Simultaneous Localization and Mapping | 同步定位与建图，节点封装的核心算法库功能 |
| RGB-D | Red-Green-Blue + Depth | 彩色图像与对齐深度图双流输入模式 |
| CLAHE | Contrast Limited Adaptive Histogram Equalization | 对比度受限自适应直方图均衡，`stereo-inertial` 节点可选图像增强 |

## 为什么重要

ORB-SLAM3 原生仓库主要面向独立二进制与 ROS 1，迁移到 ROS 2 时常遇到 `cv_bridge`、OpenCV 4、Sophus 头文件与 `message_filters` 编译兼容问题。该分支在保留 `zang09/ORB_SLAM3_ROS2` 四模态节点结构的基础上，补充了 Ubuntu 22.04 + ROS Humble + OpenCV 4.5.4 的环境说明并调整了节点默认话题（如指向 RealSense D435i 与 OAK 常用话题），可作为 ROS 2 接入 ORB-SLAM3 的轻量参照工程。

## 核心机制与资料入口

`CMakeLists.txt` 构建名为 `orbslam3` 的 `ament_cmake` 包，通过 `CMakeModules/FindORB_SLAM3.cmake` 定位外部预编译的 `ORB_SLAM3`、`DBoW2` 与 `g2o`，并编译四个可执行节点：

- **单目节点（`src/monocular/mono.cpp`、`monocular-slam-node.cpp`）**：实例化 `ORB_SLAM3::System(..., MONOCULAR)`，订阅 `/camera/color/image_raw`，经 `cv_bridge::toCvCopy` 转 `cv::Mat` 后调用 `TrackMonocular`。
- **RGB-D 节点（`src/rgbd/rgbd.cpp`、`rgbd-slam-node.cpp`）**：订阅 `/camera/color/image_raw` 与 `/camera/depth/image_rect_raw`，使用 `message_filters::sync_policies::ApproximateTime` 近似时间同步后调用 `TrackRGBD`。
- **双目与双目惯性节点（`src/stereo/`、`src/stereo-inertial/`）**：`StereoInertialNode` 订阅 `imu`、`/left/image_rect` 与 `/right/image_rect` 分别压入互斥锁保护的队列，并在独立线程 `SyncWithImu()` 中按 `maxTimeDiff = 0.01s` 对齐左右目、收集区间内 IMU 测量值（支持可选 CLAHE 增强与 `cv::remap` 极线校正），最后调用 `SLAM_->TrackStereo(imLeft, imRight, tImLeft, vImuMeas)`。所有节点在析构时关闭 SLAM 线程并保存 `KeyFrameTrajectory.txt`。

### 项目流程

```mermaid
flowchart LR
    ExtLib["预编译 ORB_SLAM3 库<br/>Sophus + Pangolin + DBoW2 + g2o"] --> CMake["colcon build<br/>FindORB_SLAM3.cmake"]
    Cfg["ORBvoc.txt + 传感器 YAML<br/>(EuRoC / TUM / D435i)"] --> Nodes["orbslam3 节点<br/>mono / rgbd / stereo / stereo-inertial"]
    CMake --> Nodes
    Topics["ROS 2 图像/IMU 话题<br/>(或 ros1_bridge 转发)"] --> Nodes
    Nodes --> Out["实时可视化与位姿跟踪<br/>退出保存 KeyFrameTrajectory.txt"]
```

## 源码运行时序图

以下以最复杂的双目惯性入口 `src/stereo-inertial/stereo-inertial.cpp` 与 `stereo-inertial-node.cpp` 为例展示运行时流程：

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "ros2 run orbslam3 stereo-inertial"
    participant Main as "main() (stereo-inertial.cpp)"
    participant SLAM as "ORB_SLAM3::System"
    participant Node as "StereoInertialNode"
    participant Thread as "SyncWithImu() 线程"

    CLI->>Main: "传入 vocabulary, settings.yaml, do_rectify, do_equalize"
    Main->>SLAM: "创建 System(..., IMU_STEREO, visualization=true)"
    Main->>Node: "构造 StereoInertialNode(&pSLAM, ...)"
    Node->>Node: "可选读取 LEFT/RIGHT 标定矩阵生成 M1l_/M2l_ 映射"
    Node->>Node: "订阅 imu, /left/image_rect, /right/image_rect"
    Node->>Thread: "启动 std::thread(&StereoInertialNode::SyncWithImu)"
    loop 回调与同步循环
        Node-->>Thread: "GrabImu / GrabImageLeft / GrabImageRight 写入队列"
        Thread->>Thread: "按 0.01s 阈值对齐双目并截取 <= tImLeft 的 IMU 序列"
        Thread->>SLAM: "SLAM_->TrackStereo(imLeft, imRight, tImLeft, vImuMeas)"
    end
    Main->>Node: "Ctrl-C 退出后析构节点 -> Shutdown() & SaveKeyFrameTrajectoryTUM"
```

图依据：`src/stereo-inertial/stereo-inertial.cpp`（`main`）、`src/stereo-inertial/stereo-inertial-node.cpp`（`StereoInertialNode`、`SyncWithImu`）与 `CMakeLists.txt`。

## 工程实践

- **路径硬编码修改**：`CMakeModules/FindORB_SLAM3.cmake` 第 8 行默认将 `ORB_SLAM3_ROOT_DIR` 写死为 `~/tools/ORB_SLAM3`（README 中指引行号来自原上游仓库），构建前必须按本地源码与编译产物位置修改该路径并确保 Sophus 已系统安装。
- **话题名与硬件耦合**：本分支代码中将单目/RGB-D 话题硬编码为 D435i 的 `/camera/color/image_raw`、`/camera/depth/image_rect_raw`，将双目惯性图像话题硬编码为 OAK 的 `/left/image_rect` 与 `/right/image_rect`（而 README 的 EuRoC 示例仍写 `/camera/left`、`/camera/right`）；接入不同相机或数据集时需使用 ROS 2 `--ros-args -r` 重映射或改写源码。
- **安装目录注释**：`CMakeLists.txt` 中 `install(DIRECTORY launch config vocabulary ...)` 被注释掉，运行节点时需通过命令行参数显式传入词汇表与配置文件路径。

## 局限

- 本页基于提交 `e53eed4` 的静态源码与文档核对，未实际编译 `ORB_SLAM3` 库或使用 ROS 2 bag / 实机传感器运行测试。
- **许可证冲突提示**：仓库根目录缺少 `LICENSE` 文件，GitHub 元数据无许可标识（`license: None`），`package.xml` 声明 `MIT`，但所依赖的外部 `ORB_SLAM3` 核心库通常采用 GPLv3；商业或闭源集成前须核查完整许可链。
- 仓库不向 ROS 2 发布位姿/点云/TF 话题，仅通过 Pangolin 窗口可视化并在退出时落盘关键帧轨迹文件。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/EndlessLoops/ORB_SLAM3_ROS2)
- [核对的 README](https://github.com/EndlessLoops/ORB_SLAM3_ROS2/blob/e53eed49b7c472c23faa0354952805f705048092/README.md)
- [CMakeLists.txt](https://github.com/EndlessLoops/ORB_SLAM3_ROS2/blob/e53eed49b7c472c23faa0354952805f705048092/CMakeLists.txt)
- [src/stereo-inertial/stereo-inertial-node.cpp](https://github.com/EndlessLoops/ORB_SLAM3_ROS2/blob/e53eed49b7c472c23faa0354952805f705048092/src/stereo-inertial/stereo-inertial-node.cpp)
- [src/rgbd/rgbd-slam-node.cpp](https://github.com/EndlessLoops/ORB_SLAM3_ROS2/blob/e53eed49b7c472c23faa0354952805f705048092/src/rgbd/rgbd-slam-node.cpp)
- [档案与版本信息](../../sources/repos/repo-endlessloops-orb-slam3-ros2.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
