---
type: entity
status: complete
project_id: repo-leonardodicaprio1-map-orbslam-ros
updated: '2026-12-10'
tags:
- repo
- github
summary: LeonardoDiCaprio1/Map_ORBSLAM_ROS 的独立仓库级详情；基于 ORB-SLAM3 与 ROS Noetic/PCL 1.13 的 RGB-D 稠密点云建图与 RViz 集成仓库。
code: https://github.com/LeonardoDiCaprio1/Map_ORBSLAM_ROS
repository_owner: LeonardoDiCaprio1
original:
- ../../sources/repos/repo-leonardodicaprio1-map-orbslam-ros.md
sources:
- ../../sources/repos/repo-leonardodicaprio1-map-orbslam-ros.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# Map_ORBSLAM_ROS 仓库详情 | LeonardoDiCaprio1/Map_ORBSLAM_ROS

## 一句话定义

`LeonardoDiCaprio1/Map_ORBSLAM_ROS` 是基于 ORB-SLAM3、ROS Noetic 与 PCL 1.13 的改进集成仓库，在原始稀疏定位基础上新增点云稠密建图与 ROS 位姿/地图发布模块，支持将自制或公开 TUM RGB-D 数据集接入 RViz 实时可视化并导出 `.pcd` 点云。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| PCL | Point Cloud Library | 开源点云处理库（本仓要求 1.13），用于融合生成并查看 `vslam.pcd` |
| PCD | Point Cloud Data | PCL 原生点云文件格式，稠密建图输出默认为 `.ros/vslam.pcd` |
| RViz | ROS Visualization | ROS 1 三维可视化工具，用于展示发布出的点云与相机轨迹 |
| ATE | Absolute Trajectory Error | 绝对轨迹误差，`evaluation/evaluate_ate_scale.py` 计算轨迹精度指标 |

## 为什么重要

原生 ORB-SLAM3 仅构建稀疏三维特征地图且 ROS 示例缺乏稠密三维点云与 RViz 集成，许多国内工程实践会自行拼接稠密建图与自定义 RGB-D 相机（如奥比中光 / RealSense）录包脚本。该仓库将这一套 Ubuntu 20.04 + ROS Noetic 下的 `build.sh` 编译流程、自制 TUM 格式转换（`get_TUM_better.py` + `associate.py`）、相机标定（`cameraCalib.py`）与 `PointCloudMapping` / `SlamDataPub` 整合在一个可执行工作区中，适合做工程参考与教学复现。

## 核心机制与资料入口

仓库沿用 ORB-SLAM3 源码树结构并在 `CMakeLists.txt` 中引入了 ROS 1 `catkin` 依赖与两个关键扩展源文件：

- **扩展核心库（`CMakeLists.txt`）**：在编译 `liborb_slam3.so` 时链接 `PCL 1.13`、`Eigen3 (>=3.3.7)`、`Pangolin`、`OpenCV 4.2` 与 `catkin` 组件（`roscpp`、`cv_bridge`、`image_transport`、`tf`），加入 `src/SlamDataPub.cc` 与 `src/PointCloudMapping.cc`，分别负责向 ROS 发布位姿/点云数据和基于关键帧深度图拼接稠密点云。
- **ROS 建图入口（`Examples/ROS/ros_rgbd_mapping.cc`、`run_rgbd_mapping.sh`）**：启动 `rgbd_mapping` 节点后同时构造 `ImageGrabber`（通过 `ApproximateTime` 同步订阅 `/camera/rgb/image_color` 与 `/camera/depth/image` 并喂入 `ORB_SLAM3::System::TrackRGBD`）与 `ImagePub`（按 10 Hz 读取磁盘 `associate.txt` 索引的彩色/深度图并向上述同名话题发布），通过私有参数 `use_rviz` 切换是否关闭 Pangolin 原生窗口以交由 RViz 渲染。
- **自制数据集与标定辅助（`README.md`、`evaluation/`）**：提供从 `rosbag` 提取 `rgb/` 与 `depth/` 并用 `associate.py` 对齐时间戳的流程，以及基于棋盘格标定生成 YAML 的脚本与 `evaluation/evaluate_ate_scale.py`（基于 Horn 闭式解对齐估计轨迹与真值计算 RMSE ATE）。

### 项目流程

```mermaid
flowchart LR
    Bag["深度相机 rosbag / TUM 数据"] --> Prep["get_TUM_better.py + associate.py<br/>导出 rgb/ depth/ 与 associate.txt"]
    Build["./build.sh<br/>编译 DBoW2/g2o/Sophus + liborb_slam3.so"] --> Node["roslaunch orb_slam3 rgbd_mapping_1.launch<br/>运行 Examples/ROS/ros_rgbd_mapping"]
    Prep --> Node
    Node --> Slam["ImagePub 发布 -> ImageGrabber 同步<br/>ORB_SLAM3::System::TrackRGBD + PointCloudMapping"]
    Slam --> Out["RViz 实时显示 + 导出 vslam.pcd 与 KeyFrameTrajectory.txt"]
```

## 源码运行时序图

以下基于 `Examples/ROS/ros_rgbd_mapping.cc` 梳理节点运行时的消息与 SLAM 跟踪流程：

```mermaid
sequenceDiagram
    autonumber
    participant Launch as "run_rgbd_mapping.sh / roslaunch"
    participant Main as "main() (ros_rgbd_mapping.cc)"
    participant SLAM as "ORB_SLAM3::System (RGBD)"
    participant Pub as "ImagePub (10 Hz)"
    participant Grab as "ImageGrabber (ApproximateTime)"

    Launch->>Main: "传入 config_dir, voc_dir, strSeq 与 ~use_rviz"
    Main->>SLAM: "创建 System(voc_dir, config_dir, RGBD, !use_rviz)"
    Main->>Grab: "订阅 /camera/rgb/image_color 与 /camera/depth/image"
    Main->>Pub: "ipub.PubliserImages()"
    Pub->>Pub: "LoadImages() 解析 strSequence/associate.txt"
    loop ros::ok() 逐帧读取图像
        Pub->>Grab: "发布 bgr8 彩色图与 mono16 深度图消息"
        Grab->>SLAM: "GrabRGBD() 调用 mpSLAM->TrackRGBD(rgb, depth, stamp)"
    end
    Main->>SLAM: "ros::spin() 结束后 Shutdown() & SaveKeyFrameTrajectoryTUM"
```

图依据：`Examples/ROS/ros_rgbd_mapping.cc`（`main`、`ImageGrabber::GrabRGBD`、`ImagePub::PubliserImages`）、`CMakeLists.txt` 与 `run_rgbd_mapping.sh`。

## 工程实践

- **路径硬编码与脚本依赖排查**：作者在 README 首页即提示 `launch` 与 `scripts` 文件夹中存在多处本机绝对路径（例如 `README.md` 示例里的 `/home/zhao/script`），直接运行前须逐一核对 `.launch` 参数；此外 `build.sh` 内按固定顺序编译 `Thirdparty/DBoW2`、`g2o`、`Sophus` 并解压 `Vocabulary/ORBvoc.txt.tar.gz`，而 `CMakeLists.txt` 硬依赖 `PCL 1.13`。
- **`ros_rgbd_mapping` 的自发自收设计**：`ros_rgbd_mapping.cc` 中的 `ImagePub` 在 `ros::spin()` 之前以同步循环按 10 Hz 读取磁盘图像并向 `/camera/rgb/image_color` 和 `/camera/depth/image` 发布，若改接在线实机相机话题流，需注意避免与离线回放节点冲突或单独裁剪节点逻辑。
- **脚本命名小差异**：`README.md` 中写了 `./run_rgb_mapping.sh`，而仓库实际脚本文件名为 `run_rgbd_mapping.sh` 与 `run_momo.sh`。

## 局限

- 本页基于提交 `fbafe04` 的静态源码与 README 核对，未搭建 Ubuntu 20.04 / ROS Noetic + PCL 1.13 环境进行编译或建图验证。
- 仓库根目录 `LICENSE` 为 `GPL-3.0`（继承自 ORB-SLAM3），而 `package.xml` 中填写为 `BSD`；同时仓内包含第三方修改代码，商业使用前须以 GPLv3 与原上游声明为准核实合规性。
- 仅支持 ROS 1（`catkin` + `roslaunch`），不兼容 ROS 2 工作流；且 `ros_rgbd_mapping.cc` 中的 `argv[1]` 为 `config_dir`、`argv[2]` 为 `voc_dir`，参数顺序与常规 ORB-SLAM 示例相反，调用时须与 `.launch` 文件匹配。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/LeonardoDiCaprio1/Map_ORBSLAM_ROS)
- [核对的 README](https://github.com/LeonardoDiCaprio1/Map_ORBSLAM_ROS/blob/fbafe0414a564505fa0d37a659e2e65eee10eede/README.md)
- [CMakeLists.txt](https://github.com/LeonardoDiCaprio1/Map_ORBSLAM_ROS/blob/fbafe0414a564505fa0d37a659e2e65eee10eede/CMakeLists.txt)
- [Examples/ROS/ros_rgbd_mapping.cc](https://github.com/LeonardoDiCaprio1/Map_ORBSLAM_ROS/blob/fbafe0414a564505fa0d37a659e2e65eee10eede/Examples/ROS/ros_rgbd_mapping.cc)
- [build.sh](https://github.com/LeonardoDiCaprio1/Map_ORBSLAM_ROS/blob/fbafe0414a564505fa0d37a659e2e65eee10eede/build.sh)
- [档案与版本信息](../../sources/repos/repo-leonardodicaprio1-map-orbslam-ros.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
