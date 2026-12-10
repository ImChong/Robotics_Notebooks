---
type: entity
status: complete
project_id: repo-sjtu-visys-m2dgr
updated: '2026-12-10'
tags:
- repo
- github
summary: SJTU-ViSYS/M2DGR 的独立仓库级详情；面向地面机器人的多模态多场景 SLAM 公开数据集、真值轨迹与传感器标定基准仓库。
code: https://github.com/SJTU-ViSYS/M2DGR
repository_owner: SJTU-ViSYS
original:
- ../../sources/repos/repo-sjtu-visys-m2dgr.md
sources:
- ../../sources/repos/repo-sjtu-visys-m2dgr.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# M2DGR 仓库详情 | SJTU-ViSYS/M2DGR

## 一句话定义

`SJTU-ViSYS/M2DGR` 是面向地面机器人导航的公开多模态 SLAM 数据集（IEEE RA-L 2021 & ICRA 2022）的官方仓库，集中提供 36 条室内外挑战序列的下载入口、传感器标定参数、真值轨迹以及主流 SLAM 系统的评估配置。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| SLAM | Simultaneous Localization and Mapping | 数据集用于测评与对标的同步定位与建图系统 |
| RTK | Real-Time Kinematic | 用于获取室外地面真值轨迹的高精度差分定位参考 |
| IMU | Inertial Measurement Unit | 随视觉、激光雷达同步采集的高频惯性传感数据 |
| VI-Sensor | Visual-Inertial Sensor | 平台搭载的视觉-惯性一体化传感器模组 |

## 为什么重要

地面机器人在日常部署中常遇到进出电梯（剧烈高度与光照变化）、全黑室内（纯视觉失效）及城市街区（GNSS 多径）等复合退化场景，而早期开源数据集往往仅覆盖单一模态或理想光照。M2DGR 将鱼眼、针孔、热红外、事件相机、32 线激光雷达、IMU 与 RTK GNSS 统一同步并配备动捕/激光跟踪仪/RTK 三类真值源，成为检验多传感器紧耦合融合系统鲁棒性的核心基准之一。

## 核心机制与资料入口

本仓库为数据集门户与评测配套仓库，而非独立 SLAM 算法实现：

1. **真值轨迹与标定资产（`GT/`、`calib/`）**：`GT/` 目录包含 `door_*`、`gate_*`、`hall_*`、`lift_*`、`room_*`、`room_dark_*`、`rotation_*`、`street_*` 与 `walk_01.txt` 等全序列参考轨迹；`calib/calibration_results.txt` 汇总相机内参及相机-IMU-LiDAR 外参标定结果（文档说明分别采用 Ocamcalib、Kalibr、Imu_utils 与 Lidar_IMU_Calib 等工具标定）。
2. **SLAM 评测配置模板（`config/`）**：内置 `config/module_sam.launch`、`my_params_camera.yaml` 与 `my_params_lidar.yaml` 演示如何在 `lvi_sam` 工程中解压图像并加载标定运行；`README.md` 另汇总了 ORB-SLAM2/3、VINS-Mono、LIO-SAM、FAST-LIO2、Fast-LIVO 等数十个生态项目的适配链接，以及后续扩展 `M2DGR-plus`、`M3DGR` 和 `Ground-Fusion` 系列索引。
3. **工具链指引（`README.md`）**：提供 ROS 压缩图像解压、基于 `sjtuyinjie/toolkit` 导出 TUM/EuRoC 格式、利用 `evo_ape tum` 分模态评估以及 `ublox2rinex` 提取 RINEX 观测的完整命令。

### 数据集使用流程

```mermaid
flowchart LR
    A["下载 M2DGR rosbag 序列与 GT/*.txt 真值"] --> B["参考 calib/calibration_results.txt 与 config/ 配参"]
    B --> C["运行外部 SLAM 节点 (如 LVI-SAM / FAST-LIO2 / ORB-SLAM3)"]
    C --> D["导出 TUM 格式估计轨迹"]
    D --> E["使用 evo_ape tum 对标评估位姿误差"]
```

## 源码运行时序图

**不适用**：本仓库为多模态地面机器人 SLAM 数据集索引、真值轨迹（`GT/*.txt`）、传感器标定结果与第三方算法（如 LVI-SAM）适配配置仓库，本身不包含独立可编译或运行的 SLAM 求解器源码。

## 工程实践

- **分模态指定 `evo` 对齐参数**：README 给出明确评测命令约定——单目视觉使用 `evo_ape tum ... -vaps`（含尺度对齐）、LiDAR SLAM 使用 `-vap`（SE3 刚体对齐）、GNSS 类方法使用 `-vp`。
- **图像与驱动兼容**：M2DGR 原始 rosbag 中的彩色图像常以压缩话题（`compressed`）存储，运行 LVI-SAM 等依赖裸图的节点前需像 `config/module_sam.launch` 一样通过 `image_transport republish` 解压。
- **开源许可范围**：`LICENSE` 与 README 声明 MIT 协议面向学术研究开放，README 另注明若用于商业用途需联系作者团队确认。

## 局限

本文档仅在固定提交 `44acebe` 对仓库目录、README 索引、标定入口与 LVI-SAM 启动配置进行静态核对，未从网盘下载约 1TB 的原始 rosbag 数据包，也未执行 `evo_ape` 复现或验证全部第三方外链配置的有效性。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/SJTU-ViSYS/M2DGR)
- [核对的 README](https://github.com/SJTU-ViSYS/M2DGR/blob/44acebee11a750768fee140bdcfce52209860f4b/README.md)
- [LVI-SAM 适配启动配置 module_sam.launch](https://github.com/SJTU-ViSYS/M2DGR/blob/44acebee11a750768fee140bdcfce52209860f4b/config/module_sam.launch)
- [档案与版本信息](../../sources/repos/repo-sjtu-visys-m2dgr.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
