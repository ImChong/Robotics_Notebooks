---
type: entity
status: complete
project_id: repo-cpymaple-orb-slam3-yolov3
updated: '2026-12-10'
tags:
- repo
- github
summary: cpymaple/ORB-SLAM3-YOLOv3 的仓库级技术解析；基于 CMakeLists.txt 与 yolo.cc/rgbd_tum_yolo.cc 源码厘清其在 ORB-SLAM3 中集成 OpenCV DNN YOLOv3 动态目标掩码的实际实现。
code: https://github.com/cpymaple/ORB-SLAM3-YOLOv3
repository_owner: cpymaple
original:
- ../../sources/repos/repo-cpymaple-orb-slam3-yolov3.md
sources:
- ../../sources/repos/repo-cpymaple-orb-slam3-yolov3.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# ORB-SLAM3-YOLOv3 仓库详情 | cpymaple/ORB-SLAM3-YOLOv3

## 一句话定义

`cpymaple/ORB-SLAM3-YOLOv3` 是在 ORB-SLAM3 v0.4 Beta 基础上通过 OpenCV DNN 接入 Darknet YOLOv3 检测并生成动态目标掩码的衍生 SLAM 仓库，新增了 `mono_kitti_yolo` 与 `rgbd_tum_yolo` 两个入口程序。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| SLAM | Simultaneous Localization and Mapping | 同步定位与建图，仓库核心继承自 ORB-SLAM3 |
| YOLO | You Only Look Once | 仓库通过 OpenCV DNN 加载的 Darknet 目标检测网络（YOLOv3） |
| DNN | Deep Neural Network | OpenCV `cv::dnn` 推理模块，用于在 C++ 中直接运行 Darknet 模型 |
| RGB-D | Red Green Blue - Depth | 彩色图像加深度图输入模式，对应 `rgbd_tum_yolo` 入口 |

## 为什么重要

在行人、车辆等动态物体较多的环境中，传统 ORB-SLAM3 直接在动态区域提取 ORB 特征点会污染位姿跟踪与局部建图。该仓库没有引入重型深度学习框架或 ROS 节点通信，而是直接借助 OpenCV `cv::dnn` 在 C++ 主进程内同步生成目标掩码并传入定制的 `TrackMonocularyolo`/`TrackRGBDyolo` 接口，适合理解纯 C++ 静态编译方式为特征法 SLAM 增加动态目标过滤的改造切入点。

## 核心机制与资料入口

虽然仓库 `README.md` 仍保留原版 ORB-SLAM3 说明，但核对 `CMakeLists.txt`、`include/yolo.h`、`src/yolo.cc` 与示例源码可确认以下实际改动：

1. **构建改动（`CMakeLists.txt`）**：在共享库 `ORB_SLAM3` 中新增编译 `src/yolo.cc` 与 `include/yolo.h`，并在示例可执行文件中额外构建 `Examples/RGB-D/rgbd_tum_yolo` 与 `Examples/Monocular/mono_kitti_yolo`。
2. **YOLOv3 动态掩码模块（`include/yolo.h` & `src/yolo.cc`）**：定义 `yolov3::yolov3Segment` 类；构造函数从固定相对路径 `src/yolo/coco.names`、`src/yolo/yolov3.cfg` 与 `src/yolo/yolov3.weights` 加载 Darknet 网络，并显式配置 `DNN_BACKEND_OPENCV` 与 `DNN_TARGET_CPU`；`Segmentation(cv::Mat &image)` 将输入缩放为 `160x160` blob 推理，经 `postprocess()` 置信度阈值（`0.5`）过滤并调用 15 px 椭圆核 `cv::dilate` 膨胀掩码，最终返回 `1 - maskyolodil` 供前端忽略动态区特征。
3. **带掩码跟踪入口（`mono_kitti_yolo.cc` & `rgbd_tum_yolo.cc`）**：当传入对应命令行参数数量（单目 `argc == 5`、RGB-D `argc == 6`）时实例化 `yolov3Segment`，逐帧计算 `mask = yolo->Segmentation(im)`，并调用 `SLAM.TrackMonocularyolo(...)` 或 `SLAM.TrackRGBDyolo(...)` 完成带掩码的相机跟踪；结束后导出 TUM 格式轨迹 `CameraTrajectory.txt` 与 `KeyFrameTrajectory.txt`。

### 项目流程

```mermaid
flowchart LR
    A["EuRoC / KITTI / TUM 图像序列"] --> B["yolov3Segment::Segmentation (OpenCV DNN CPU)"]
    B --> C["置信度过滤 + 15px 椭圆核膨胀生成静态掩码"]
    C --> D["TrackMonocularyolo / TrackRGBDyolo"]
    A --> D
    D --> E["ORB-SLAM3 局部建图与回环"]
    E --> F["导出 CameraTrajectory.txt / KeyFrameTrajectory.txt"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Main as "rgbd_tum_yolo / mono_kitti_yolo"
    participant YOLO as "yolov3::yolov3Segment"
    participant DNN as "cv::dnn::Net (Darknet CPU)"
    participant SLAM as "ORB_SLAM3::System"

    Main->>YOLO: new yolov3Segment() 加载 coco.names / yolov3.cfg / yolov3.weights
    Main->>SLAM: ORB_SLAM3::System(vocab, settings, sensor, true)
    loop 遍历序列每一帧
        Main->>YOLO: Segmentation(im)
        YOLO->>DNN: setInput(160x160 blob) 与 forward()
        DNN-->>YOLO: 输出检测框张量 outs
        YOLO->>YOLO: postprocess() + dilate() 生成反向二值掩码 mask
        YOLO-->>Main: 返回 mask
        Main->>SLAM: TrackRGBDyolo(imRGB, imD, mask, tframe) 或 TrackMonocularyolo(...)
    end
    Main->>SLAM: Shutdown() 并 SaveTrajectoryTUM("CameraTrajectory.txt")
```

图依据：`src/yolo.cc`、`include/yolo.h`、`Examples/RGB-D/rgbd_tum_yolo.cc` 与 `Examples/Monocular/mono_kitti_yolo.cc`。

## 工程实践

- **硬编码路径与分辨率**：`src/yolo.cc` 中模型路径硬编码为当前工作目录下的 `src/yolo/yolov3.cfg` 与 `src/yolo/yolov3.weights`，`Segmentation()` 内的输入尺寸写死为 `160x160`、输出掩码默认写死为 `480x640`（TUM 分辨率，KITTI 尺寸被注释掉），切换数据集或运行目录时需同步修改源码重新编译。
- **推理设备与性能基线**：当前固定使用 `DNN_TARGET_CPU`，且仅在特定 `argc` 参数个数下才启用 YOLOv3（未传掩码参数时退化为全 1 静态掩码）；对比实验时需保持相同的图像分辨率、时间同步、轨迹对齐方式并单报跟踪耗时与丢失情况。

## 局限

- 本页是对固定提交 `2da0aac` 的静态源码核对，未下载 Darknet 权重文件、未编译构建 `ORB_SLAM3`，也未在 TUM/KITTI 上运行或评测动态剔除效果。
- 仓库继承自 ORB-SLAM3（`GPLv3` 许可），且 `README.md` 与实际 `yolo.cc` 改造脱节（未说明权重获取途径及新增参数）。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/cpymaple/ORB-SLAM3-YOLOv3)
- [核对的 README](https://github.com/cpymaple/ORB-SLAM3-YOLOv3/blob/2da0aac1874eee9e64abf955042d1296abca7594/README.md)
- [CMakeLists.txt](https://github.com/cpymaple/ORB-SLAM3-YOLOv3/blob/2da0aac1874eee9e64abf955042d1296abca7594/CMakeLists.txt)
- [src/yolo.cc](https://github.com/cpymaple/ORB-SLAM3-YOLOv3/blob/2da0aac1874eee9e64abf955042d1296abca7594/src/yolo.cc)
- [Examples/RGB-D/rgbd_tum_yolo.cc](https://github.com/cpymaple/ORB-SLAM3-YOLOv3/blob/2da0aac1874eee9e64abf955042d1296abca7594/Examples/RGB-D/rgbd_tum_yolo.cc)
- [档案与版本信息](../../sources/repos/repo-cpymaple-orb-slam3-yolov3.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
