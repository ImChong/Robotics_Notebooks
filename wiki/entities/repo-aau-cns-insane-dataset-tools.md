---
type: entity
status: complete
project_id: repo-aau-cns-insane-dataset-tools
updated: '2026-12-10'
tags:
- repo
- github
summary: aau-cns/insane_dataset_tools 的独立仓库级详情；面向 INSANE 多传感器无人机数据集的标定、真值生成与 CSV/ROS bag 转换工具集。
code: https://github.com/aau-cns/insane_dataset_tools
repository_owner: aau-cns
original:
- ../../sources/repos/repo-aau-cns-insane-dataset-tools.md
sources:
- ../../sources/repos/repo-aau-cns-insane-dataset-tools.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# insane_dataset_tools 仓库详情 | aau-cns/insane_dataset_tools

## 一句话定义

`aau-cns/insane_dataset_tools` 是多传感器估计导航下的独立项目，提供 INSANE 跨领域无人机数据集（18 路传感器，涵盖室内动捕、室外 RTK 与室外-室内过渡段）的传感器标定、ROS bag 提取、真值对齐与 CSV/ROS bag 双向导出工具链。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| INSANE | Cross-Domain UAV Data Sets with Increased Number of Sensors | 对应无人机多传感器跨领域数据集名称 |
| VIO | Visual-Inertial Odometry | 视觉惯性里程计，数据集初始化与测试目标之一 |
| RTK | Real-Time Kinematic | 实时动态差分定位，提供室外厘米级参考真值 |
| ENU | East-North-Up | 东北天局部笛卡尔坐标系，用于 GNSS 坐标投影与轨迹对齐 |
| UWB | Ultra-Wideband | 超宽带测距模块（Decawave/Neuhold），通过自定义消息记录 |

## 为什么重要

多传感器状态估计器（如 VIO、GNSS-IMU-UWB 紧/松耦合滤波与因子图）的评测往往受限于真值坐标系不统一与传感器退化工况缺失。`aau-cns/insane_dataset_tools` 将原论文（arXiv:2210.09114）配套的标定（磁力计内/外参、ArUco 基准板标定）、原始 ROS bag 切分、ENU 坐标转换以及室外到室内过渡段轨迹拼接脚本公开，使研究者既可直接将官网导出的 CSV 与 PNG 还原为 `insane_dataset.bag`，也可从原始录制包重新执行标定与真值生成。

## 核心机制与资料入口

仓库按“标定—原始包提取—视觉标签处理—ROS bag 封装”四条链路组织：

- **自定义 ROS 消息与环境**：`catkin_ws/src/insane_msgs` 定义了 `MotorSpeed.msg` 与 `TagDistance.msg`；`docker/dockerfile`（基于 `ros:noetic-robot` 并拉取 `fiducial_msgs`）与 `conda_environment/env_insane.yml` 提供运行依赖。
- **MATLAB 核心提取与标定**：`data_extraction/extract_data.m` 读取每个序列的 `settings.yaml`，经 `matlab_rosbag-0.5.0-linux64` 解析原始 ROS bag 并导出文本/CSV 与 `.mat` 工作区；`calibration/mag/` 提供旋转椭球拟合与静止段交互选取（`mag_intrinsic_calibration.m`、`mag_extrinsic_calibration.m`、`mag_write_yaml.m`）；`data_extraction/gps_mag_orientation.m` 与 `data_extraction/data_stitching.m` 分别生成室外姿态真值并将 RTK、ArUco 标签与动捕段对齐输出 `transition_gt_in_moap.csv` / `transition_gt_in_gps.csv`。
- **Python ROS bag 后处理**：`post_scripts/export_nav_img.py` 与 `post_scripts/export_stereo_img.py` 按 `export/time_info.yaml` 的 `[t_begin, t_end]` 裁剪并导出单目与双目鱼眼灰度图；`post_scripts/export_tag_data.py` 使用内置针孔内参与 `radtan` 畸变模型去畸变，检测 `DICT_7X7_250` ArUco 标记并写入 `FiducialTransformArray`；`post_scripts/csv2bag.py` 遍历当前目录传感器 CSV 与 `img/` 图像重新封装为 `insane_dataset.bag`。

### 项目流程

```mermaid
flowchart LR
    RawBag["原始 ROS bag + settings.yaml"] --> Extract["data_extraction/extract_data.m<br/>解析各路话题与时间戳裁剪"]
    Extract --> MagCal["calibration/mag/*.m<br/>磁力计内参/外参标定"]
    Extract --> GpsGt["data_extraction/gps_mag_orientation.m<br/>ENU 投影与姿态真值求解"]
    RawBag --> TagExport["post_scripts/export_tag_data.py<br/>去畸变与 ArUco 位姿导出"]
    TagExport --> TagCal["fiducial_marker/tag_calibration/*.m<br/>标签场联合标定"]
    TagCal --> Stitch["data_extraction/data_stitching.m<br/>动捕/标签/RTK 过渡段对齐"]
    GpsGt --> Stitch
    RawBag --> ImgExport["export_nav_img.py / export_stereo_img.py<br/>导出 PNG 与时间戳 CSV"]
    Stitch --> CsvDir["标准 CSV + PNG 数据包"]
    ImgExport --> CsvDir
    CsvDir --> Csv2Bag["post_scripts/csv2bag.py<br/>重构 insane_dataset.bag"]
```

## 源码运行时序图

以下以面向外部使用者的标准“CSV/PNG 重建 ROS bag”入口 `post_scripts/csv2bag.py` 与“原始图像去畸变与 ArUco 导出”入口 `post_scripts/export_tag_data.py` 为主线展示运行时调用链：

```mermaid
sequenceDiagram
    autonumber
    participant User as "User / Docker"
    participant Csv2Bag as "post_scripts/csv2bag.py"
    participant Rosbag as "rosbag.Bag & CvBridge"
    participant TagScript as "post_scripts/export_tag_data.py"

    User->>Csv2Bag: "python3 csv2bag.py (在单序列数据目录运行)"
    Csv2Bag->>Csv2Bag: "main() 递归扫描 *.csv 并匹配 sensor_list 23 个 data_module"
    Csv2Bag->>Rosbag: "打开 insane_dataset.bag ('w')"
    loop 每个已匹配的传感器模块
        Csv2Bag->>Csv2Bag: "调用 write_imu_msg / write_pose_msg / write_img_msg 等"
        Csv2Bag->>Rosbag: "按时间戳 +1e-9s 写入 sensor_msgs/geometry_msgs/insane_msgs"
    end
    User->>TagScript: "python3 export_tag_data.py input.bag output.bag"
    TagScript->>TagScript: "main() 读取 tag_info.yaml 并计算 cv.initUndistortRectifyMap"
    TagScript->>Rosbag: "遍历 /mission_cam/image_raw 消息"
    TagScript->>TagScript: "cv.remap 去畸变 + cv.aruco.detectMarkers 检测 DICT_7X7_250"
    TagScript->>Rosbag: "estimatePoseSingleMarkers 并写入 /marker_detections"
```

图依据：`post_scripts/csv2bag.py`（`main`、`data_module` 及各 `write_*_msg` 函数）与 `post_scripts/export_tag_data.py`（`main`）。

## 工程实践

- **自定义消息编译前提**：`csv2bag.py` 显式导入 `insane_msgs.msg.MotorSpeed` 与 `TagDistance`，`export_tag_data.py` 依赖 `fiducial_msgs.msg.FiducialTransformArray`；运行 Python 脚本前须先在 `catkin_ws` 中执行 `catkin build fiducial_msgs insane_msgs` 并 `source devel/setup.bash`，或直接使用官方镜像 `aaucns/insane_dataset_env:latest`（按 `docker/dockerfile` 预置 ROS Noetic 与上述工作空间）。
- **单序列目录隔离**：`csv2bag.py` 使用 `os.walk(os.getcwd())` 按文件名匹配 `px4_imu.csv`、`rs_imu.csv`、`ground_truth_8hz.csv` 等固定文件名，并要求图像位于对应 CSV 同级 `img/` 目录下；因此同一目录树内只能放置单个实验序列。
- **高分辨率 ArUco 参数适配**：`export_tag_data.py` 针对 `2056x1542` 分辨率图像将 `adaptiveThreshWinSizeMin/Max` 调大至 `141`–`251`（远高于 OpenCV 默认值），并保留 `export_tag_thrs_images` 调试开关用于排查室外强光下的标签漏检。

## 局限

- 本页基于提交 `9a1c8c0` 的静态代码与文档核对，未下载实际数据集 ROS bag、未启动 MATLAB 环境或 Docker 容器执行实测与基准评测。
- **许可证限制**：`LICENSE` 采用 `BSD-2-Clause` 附加非商业限制条款，明确禁止出售软件及基于其功能的收费托管/咨询服务，学术场景使用需按 `README.md` 引用论文；商用前需另行核对授权边界。
- README 中部分脚本文件名与仓库实际路径存在轻微差异（如 README 提及 `export_ids_img.py`、`export_realsense_img.py` 与 `data_sitching.m`，实际提交树中对应文件为 `post_scripts/export_nav_img.py`、`post_scripts/export_stereo_img.py` 与 `data_extraction/data_stitching.m`）。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/aau-cns/insane_dataset_tools)
- [核对的 README](https://github.com/aau-cns/insane_dataset_tools/blob/9a1c8c0fdd195f2d869fff292f2ce5b273c5a03d/README.md)
- [data_extraction/extract_data.m](https://github.com/aau-cns/insane_dataset_tools/blob/9a1c8c0fdd195f2d869fff292f2ce5b273c5a03d/data_extraction/extract_data.m)
- [post_scripts/csv2bag.py](https://github.com/aau-cns/insane_dataset_tools/blob/9a1c8c0fdd195f2d869fff292f2ce5b273c5a03d/post_scripts/csv2bag.py)
- [post_scripts/export_tag_data.py](https://github.com/aau-cns/insane_dataset_tools/blob/9a1c8c0fdd195f2d869fff292f2ce5b273c5a03d/post_scripts/export_tag_data.py)
- [档案与版本信息](../../sources/repos/repo-aau-cns-insane-dataset-tools.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
