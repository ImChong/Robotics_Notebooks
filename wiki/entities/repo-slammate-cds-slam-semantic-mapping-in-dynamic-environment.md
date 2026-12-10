---
type: entity
status: complete
project_id: repo-slammate-cds-slam-semantic-mapping-in-dynamic-environment
updated: '2026-12-10'
tags:
- repo
- github
summary: SlamMate/CDS-SLAM-Semantic-mapping-in-dynamic-environment 的独立仓库级详情；在 ORB-SLAM3 前端引入 TensorRT 优化 YOLOX 检测并剔除动态行人特征点，结合图割与 PCL 构建语义点云地图。
code: https://github.com/SlamMate/CDS-SLAM-Semantic-mapping-in-dynamic-environment
repository_owner: SlamMate
original:
- ../../sources/repos/repo-slammate-cds-slam-semantic-mapping-in-dynamic-environment.md
sources:
- ../../sources/repos/repo-slammate-cds-slam-semantic-mapping-in-dynamic-environment.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# CDS-SLAM-Semantic-mapping-in-dynamic-environment 仓库详情 | SlamMate/CDS-SLAM-Semantic-mapping-in-dynamic-environment

## 一句话定义

`SlamMate/CDS-SLAM-Semantic-mapping-in-dynamic-environment` 是基于 ORB-SLAM3 改进的动态环境语义 RGB-D SLAM 工程（本科毕设实现），利用 TensorRT 加速的 YOLOX 检测动态行人并剔除对应特征点，同时为三维点云地图进行语义着色。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| RGB-D | Red-Green-Blue + Depth | 彩色与深度图像输入模态（主测试入口为 `Examples/RGB-D/rgbd_tum.cc`） |
| TRT | TensorRT | `engine/model_trt.engine` 与 `NvInfer.h` 所依赖的 NVIDIA GPU 推理优化引擎 |
| PCL | Point Cloud Library | `CMakeLists.txt` 链接的 PCL 1.10 库，用于 `pointcloudmapping.cc` 构建彩色语义点云 |
| ATE | Absolute Trajectory Error | `evaluation/evaluate_ate_scale.py` 计算的绝对轨迹误差评价指标 |

## 为什么重要

经典视觉 SLAM 假设场景静态，行人等动态物体会导致帧间特征误匹配与相机位姿漂移。该项目在 ORB-SLAM3 框架上融合了 Crowd-SLAM 目标检测线程与 Semantic-SLAM 点云着色思想，同时包含 TensorRT 推理接口、基于 `gco-v3.0` 的图割分割代码与 TUM 轨迹自动评测脚本（`associate.py` / `evaluate_ate_scale.py`），是研究动态语义 SLAM 经典工程改造的直观样本。

## 核心机制与资料入口

- **编译与工程结构（`build.sh`、`CMakeLists.txt`）**：`build.sh` 依次编译 `Thirdparty/DBoW2`、`g2o`、`Sophus`，解压 `ORBvoc.txt.tar.gz`，再构建共享库 `libORB_SLAM3.so` 与示例程序 `Examples/RGB-D/rgbd_tum`；`CMakeLists.txt` 声明依赖 C++14、OpenCV 4.4、Eigen3、Pangolin、Boost、CUDA、TensorRT（`NvInfer.h`）以及 PCL 1.10。
- **动态前端剔除与语义建图（`include/Detector.h`、`src/System.cc`、`src/pointcloudmapping.cc`、`src/segmentation.cc`）**：
  - `Examples/RGB-D/rgbd_tum.cc` 按 TUM 关联文件读入成对彩色图与深度图，实例化 `ORB_SLAM3::System(..., ORB_SLAM3::System::RGBD, true)` 并逐帧调用 `TrackRGBD`。
  - `Detector` 类（改编自 Crowd-SLAM）封装图像检测线程与 `dynamic_boxes`，在前端定位阶段过滤落在行人检测框内的特征点，再交由 `Tracking`、`LocalMapping` 与 `LoopClosing` 求解位姿；`pointcloudmapping` 与 `segmentation` / `gco-v3.0` 模块接收语义结果对三维稠密点云着色。

### 项目流程

```mermaid
flowchart LR
    RGBD["TUM RGB-D 图像序列 (rgbd_tum.cc)"] -->|"ORB_SLAM3::System::TrackRGBD()"| Det["Detector (YOLOX / TensorRT 检测行人框)"]
    RGBD --> Track["ORB 特征提取与 Tracking"]
    Det -->|"过滤 dynamic_boxes 内特征点"| Track
    Track -->|"局部建图与回环"| Pose["相机位姿估计与 CameraTrajectory"]
    Det -->|"语义标签 + gco-v3.0 分割"| Map["pointcloudmapping 三维语义着色点云"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "rgbd_tum (rgbd_tum.cc)"
    participant Sys as "ORB_SLAM3::System (System.cc)"
    participant Det as "ORB_SLAM3::Detector (Detector.h)"
    participant Track as "Tracking / LocalMapping"
    participant Map as "PointCloudMapping"

    CLI->>CLI: LoadImages() 读取 TUM RGB-D association 列表
    CLI->>Sys: System(vocFile, settingsFile, RGBD, bUseViewer=true)
    Sys->>Det: 初始化检测器与后台检测/建图线程
    loop 遍历序列每一帧 (ni = 0..nImages-1)
        CLI->>Sys: TrackRGBD(imRGB, imD, tframe)
        Sys->>Det: 传入当前图像并更新 dynamic_boxes
        Det-->>Track: 提供行人边界框以剔除动态特征点
        Track->>Map: 传递关键帧深度与语义检测结果
        Map->>Map: 执行点云拼接与语义着色
    end
    CLI->>Sys: Shutdown() 并保存轨迹供 evaluate_ate_scale.py 评测
```

*图依据：`CMakeLists.txt`、`build.sh`、`Examples/RGB-D/rgbd_tum.cc`、`include/Detector.h` 与 `src/System.cc`。*

## 工程实践

- **作者明确指出的功能局限**：`README.md` 明确说明两点已知缺陷：（1）定位阶段仅滤除了行人（human/people）边界框内的特征点，无法应对车辆、推车等其他动态物体；（2）建图模块未做精细实例/语义分割，直接按检测框染色会导致背景或非目标物体点云误着色。
- **二进制产物随仓风险**：仓库中提交了预构建的 `lib/libORB_SLAM3.so`、`Examples/RGB-D/rgbd_tum` 与 `engine/model_trt.engine`（TensorRT 序列化引擎强绑定特定 GPU 架构与 TensorRT 版本），在异构显卡上通常需重新生成 `.engine` 并重新执行 `build.sh`。
- **路径与库版本硬编码**：`CMakeLists.txt` 严格检查 `OpenCV 4.4` 与 `PCL 1.10`，若本机版本不同需手动调整 CMake 约束与头文件路径。

## 局限

- 本页基于固定提交 `ba1f7280eddd` 的构建文件、源码入口与头文件静态核对，未在本环境编译运行 `build.sh`、`rgbd_tum` 或 TensorRT 推理。
- 仓库以 GPL-3.0 协议开源（继承自 ORB-SLAM3），同时内嵌 `gco-v3.0` 与 Crowd-SLAM 改编代码，商业或闭源集成时须核查各组件许可兼容性。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/SlamMate/CDS-SLAM-Semantic-mapping-in-dynamic-environment)
- [核对的 README](https://github.com/SlamMate/CDS-SLAM-Semantic-mapping-in-dynamic-environment/blob/ba1f7280eddd56d1f2a88b0fc80cfdfc83d09e08/README.md)
- [CMakeLists.txt](https://github.com/SlamMate/CDS-SLAM-Semantic-mapping-in-dynamic-environment/blob/ba1f7280eddd56d1f2a88b0fc80cfdfc83d09e08/CMakeLists.txt)
- [Examples/RGB-D/rgbd_tum.cc](https://github.com/SlamMate/CDS-SLAM-Semantic-mapping-in-dynamic-environment/blob/ba1f7280eddd56d1f2a88b0fc80cfdfc83d09e08/Examples/RGB-D/rgbd_tum.cc)
- [include/Detector.h](https://github.com/SlamMate/CDS-SLAM-Semantic-mapping-in-dynamic-environment/blob/ba1f7280eddd56d1f2a88b0fc80cfdfc83d09e08/include/Detector.h)
- [档案与版本信息](../../sources/repos/repo-slammate-cds-slam-semantic-mapping-in-dynamic-environment.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
