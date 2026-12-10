---
type: entity
status: complete
project_id: repo-ucr-robotics-citrus-farm-dataset
updated: '2026-12-10'
tags:
- repo
- github
summary: UCR-Robotics/Citrus-Farm-Dataset 的独立仓库级详情；收录 CitrusFarm 果园多模态导航与农作物监测数据集的传感器配置、标定文档及 Python 下载/解包/IMU 滤波工具链。
code: https://github.com/UCR-Robotics/Citrus-Farm-Dataset
repository_owner: UCR-Robotics
original:
- ../../sources/repos/repo-ucr-robotics-citrus-farm-dataset.md
sources:
- ../../sources/repos/repo-ucr-robotics-citrus-farm-dataset.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# Citrus-Farm-Dataset 仓库详情 | UCR-Robotics/Citrus-Farm-Dataset

## 一句话定义

`UCR-Robotics/Citrus-Farm-Dataset` 是基于 Clearpath Jackal 轮式移动平台采集的柑橘园多模态定位、建图与作物监测数据集仓库（ISVC 2023），包含 9 种传感模态文档、标定说明与 Python 数据处理脚本。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| NIR | Near-Infrared | 近红外模态，由 Mapir Survey3（R-G-NIR）相机以 10 Hz 采集 |
| RTK | Real-Time Kinematic | 实时动态差分定位，Piksi 接收机全程运行在 fixed 模式并生成真值轨迹 |
| ATE | Absolute Trajectory Error | 绝对轨迹误差，文档建议先统一变换至 GPS 坐标系再做 SVD 对齐评测 |
| IMU | Inertial Measurement Unit | 惯性测量单元，主 IMU 为 Microstrain GX5，另含 ZED2i 内置 IMU |

## 为什么重要

果园等半结构化农业场景存在树冠遮挡、强光/阴影变化及重复垄沟纹理，通用城市/室内 SLAM 数据集难以覆盖多光谱视觉与退化几何特征。`Citrus-Farm-Dataset` 在同一平台同步记录热成像、黑白全局快门、R-G-NIR、立体 RGB-D、LiDAR、轮式里程计与 RTK 真值，并开源了分模态下载与 ROS1 rosbag 解包工具，方便跨模态定位建图与农作物监测对照实验。

## 核心机制与资料入口

- **传感器与话题布局（`docs/calibration.md`、`docs/download.md`）**：主传感器统一按 10 Hz 同步采集以匹配激光雷达频率并控制存储体积，包括 FLIR Blackfly 单目黑白（1440×1080 全局快门）、FLIR ADK 热成像（640×512 全局快门）、Stereolabs ZED2i 立体 RGB 与深度（1280×720 卷帘快门）、Mapir Survey3 R-G-NIR（1280×720 卷帘快门）、Velodyne LiDAR（`/velodyne_points`）、Microstrain GX5 IMU、Jackal 轮式里程计与 Piksi GPS-RTK（固定解 `/piksi/navsatfix_best_fix` 与后处理 WGS84 真值 `/gps/fix/odometry`）。
- **分块归档与标定结果**：全数据集包含 7 个序列（`01_13B_Jackal` 至 `07_14B_Jackal`，共 1.7 小时、7.5 km、1.3 TB），按 4 GB 分块并按传感器前缀拆分为 `adk_*.bag`、`base_*.bag`、`blackfly_*.bag`、`mapir_*.bag`、`odom_*.bag` 与 `zed_*.bag`。多相机与 IMU-相机联合内参/外参由 Kalibr 标定，LiDAR-相机由 ACFR `cam_lidar_calibration` 标定，IMU 噪声参数由 `allan_variance_ros` 标定（`microstrain_gx5.yaml`），LiDAR-GPS 与 LiDAR-`base_link` 由 CAD 测量给出。
- **Python 配套脚本（`scripts/`）**：`download_citrusfarm.py` 从 GitHub 读取 `dataset_file_list.yaml` 后按 `folder_list` 与 `modality_list` 从 AWS S3 拉取文件并逐一校验 MD5；`bag2files.py` 使用 `rosbag`、`CvBridge` 与 `sensor_msgs.point_cloud2` 将各传感器话题批量导出为 CSV、`.jpg`、ASCII `.pcd` 与 `.txt`；`gen_dataset_file_list.py` 遍历本地目录生成 MD5 清单；`imu_filter.py` 提供 `KalmanFilterNode`，订阅 `/microstrain/imu/data` 并以固定步长 `dt = 0.005` 的一维卡尔曼滤波修正重复时间戳后发布至 `/microstrain/imu/data_filtered`。

### 数据下载与处理流程

```mermaid
flowchart LR
  S3["AWS S3 数据桶 (ucr-robotics/citrus-farm-dataset)"] --> DL["scripts/download_citrusfarm.py (按模态下载 + MD5 校验)"]
  DL --> Bags["按传感器前缀分块的 ROS1 Bags (adk/base/blackfly/mapir/odom/zed)"]
  Bags --> BagPlay["rosbag play 多包按时间戳同步回放"]
  Bags --> Extract["scripts/bag2files.py (提取图像/PCD/CSV)"]
  Bags --> ImuFix["scripts/imu_filter.py (平滑并重发布 IMU 时间戳)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  actor User as "用户 (CLI / ROS1)"
  participant DL as "download_citrusfarm.py"
  participant S3 as "AWS S3 与 dataset_file_list.yaml"
  participant Bag2 as "bag2files.py (extract_data_from_bag)"
  participant Filter as "imu_filter.py (KalmanFilterNode)"

  User->>DL: "配置 folder_list / modality_list 并执行下载"
  DL->>S3: "GET dataset_file_list.yaml 与目标 rosbag"
  DL->>DL: "ComputeMD5() 校验并重下不匹配文件"
  User->>Bag2: "python bag2files.py <src_folder> <output_folder>"
  Bag2->>Bag2: "filter_rosbags() + process_data_by_msg_type() 导出 JPG/PCD/CSV"
  User->>Filter: "rosrun / python3 scripts/imu_filter.py"
  Filter->>Filter: "订阅 /microstrain/imu/data -> kalman_filter(dt=0.005) -> 发布 data_filtered"
```

图依据：基于提交 `e1d1d5b218b34f36891671585708a062e369de9b` 的 [`scripts/download_citrusfarm.py`](https://github.com/UCR-Robotics/Citrus-Farm-Dataset/blob/e1d1d5b218b34f36891671585708a062e369de9b/scripts/download_citrusfarm.py)、[`scripts/bag2files.py`](https://github.com/UCR-Robotics/Citrus-Farm-Dataset/blob/e1d1d5b218b34f36891671585708a062e369de9b/scripts/bag2files.py) 与 [`scripts/imu_filter.py`](https://github.com/UCR-Robotics/Citrus-Farm-Dataset/blob/e1d1d5b218b34f36891671585708a062e369de9b/scripts/imu_filter.py) 源码通读。

## 工程实践

- **按需下载而非整库拉取**：全量数据达 1.3 TB；建议在 `download_citrusfarm.py` 中裁剪 `folder_list` 与 `modality_list`（如仅取 `base` + `zed` + `odom`），或使用 `aws s3 sync --no-sign-request` 指定子目录。
- **时间同步与外参对齐注意**：`docs/download.md` 指出不同相机硬件时钟晶振存在漂移差异，`/*/time_reference` 仅作参考，常规评测应优先采用 ROS 软件时间戳；同时单 GPS 天线仅提供 3D 位置，LiDAR-GPS 外参中的四元数无实际约束意义，计算 ATE 前需将估计轨迹转换至 GPS 坐标系并用 SVD 对齐。
- **离线解包依赖**：`bag2files.py` 直接依赖 ROS1 `rosbag`、`cv_bridge`、`sensor_msgs.point_cloud2` 与 `cv2`，且需要本地存在对应 `.bag` 文件。

## 局限

- 本条目为针对提交 `e1d1d5b2` 的静态源码与文档核对，未实际从 AWS S3 拉取 1.3 TB rosbag 数据或运行 `bag2files.py` / `imu_filter.py` 实测数据完整性。
- 里程计基准评测脚本并不在本仓库内，而是独立托管于文档指向的 `UCR-Robotics/Odometry-Benchmark`。
- 仓库 `LICENSE` 声明为 CC BY-SA 4.0（要求署名与相同方式共享）；`docs/download.md` 中的 S3、Google Drive 与 Baidu Pan 外部链接可用性取决于第三方托管状态。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/UCR-Robotics/Citrus-Farm-Dataset)
- [核对的 README](https://github.com/UCR-Robotics/Citrus-Farm-Dataset/blob/e1d1d5b218b34f36891671585708a062e369de9b/README.md)
- [docs/download.md](https://github.com/UCR-Robotics/Citrus-Farm-Dataset/blob/e1d1d5b218b34f36891671585708a062e369de9b/docs/download.md)
- [docs/calibration.md](https://github.com/UCR-Robotics/Citrus-Farm-Dataset/blob/e1d1d5b218b34f36891671585708a062e369de9b/docs/calibration.md)
- [scripts/bag2files.py](https://github.com/UCR-Robotics/Citrus-Farm-Dataset/blob/e1d1d5b218b34f36891671585708a062e369de9b/scripts/bag2files.py)
- [档案与版本信息](../../sources/repos/repo-ucr-robotics-citrus-farm-dataset.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
