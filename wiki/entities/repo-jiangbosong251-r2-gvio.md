---
type: entity
status: complete
project_id: repo-jiangbosong251-r2-gvio
updated: '2026-12-10'
tags:
- repo
- github
summary: JiangboSong251/R2-GVIO 的仓库级技术解析；核实该提交下仅含论文概述与 SYSU-Campus-GVI-Dataset 数据集 rosbag 规范及下载入口，尚无算法源码。
code: https://github.com/JiangboSong251/R2-GVIO
repository_owner: JiangboSong251
original:
- ../../sources/repos/repo-jiangbosong251-r2-gvio.md
sources:
- ../../sources/repos/repo-jiangbosong251-r2-gvio.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# R2-GVIO 仓库详情 | JiangboSong251/R2-GVIO

## 一句话定义

`JiangboSong251/R2-GVIO` 是针对城市峡谷与室内外切换场景的 GNSS-视觉-惯性状态估计论文（IEEE IoT-J 2024）官方关联仓库，在当前核对提交下实际作为 **SYSU-Campus-GVI-Dataset** 数据集发布与论文索引主页使用。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| GVIO | GNSS-Visual-Inertial Odometry | 融合卫星定位、视觉重投影与惯性预积分的组合里程计 |
| RTK | Real-Time Kinematic | 数据集中 VRTK2 模块以 5 Hz 输出的实时动态差分 GNSS 位置测量 |
| IMU | Inertial Measurement Unit | 采集端 Bosch BMI055 六自由度惯性传感器（200 Hz，时间戳精度 50 微秒） |
| VIO | Visual-Inertial Odometry | 视觉-惯性里程计，在 GNSS 遮挡退化时提供局部连续状态约束 |

## 为什么重要

在城市高楼峡谷、地下车库或室内外连续穿行场景下，纯 VIO 会产生累积漂移，而常规 GNSS 又会因多径效应或信号中断产生跳变。`R2-GVIO` 提供的 **SYSU-Campus-GVI-Dataset** 专门针对“城市峡谷（Dormitory/Engineering Building）、室内外往返（Gymnasium/Medical Building）、重复纹理操场（Athletic Field）与大尺度校园（SYSU Campus）”六类困难场景采集了同步的全局快门双目图像、200 Hz IMU 与双天线 RTK rosbag 数据，可作为多传感器融合定位算法的测试基准。

## 核心机制与资料入口

核对仓库全部目录树（仅 `LICENSE` 与 `README.md`），文档包含两大部分内容：

1. **R2-GVIO 方法概览**：在单目/双目优化型 VIO 因子图框架中联合融合 GNSS RTK 位置残差、视觉重投影误差与 IMU 预积分；针对城市遮挡引入基于速度约束的在线 GNSS 异常值检测与剔除机制，并通过 GNSS 辅助初始化同时估计重力方向、IMU 零偏与局部-全局坐标系外参。
2. **SYSU-Campus-GVI-Dataset 传感器与数据规范**：硬件平台集成了 RealSense D455（OV9782 全局快门双目 1280×800 @ 30 fps、Bosch BMI055 IMU @ 200 Hz）与 VRTK2（双 u-blox ZED-F9P 接收机 + 双 AH 3232 天线 @ 5 Hz），六个序列合计约 3611 s、16456 m，通过百度网盘提供 rosbag 下载。

### 项目流程

```mermaid
flowchart LR
    A["D455 双目 (/camera/infra1, infra2 @ 30Hz)"] --> D["SYSU-Campus-GVI Rosbag 数据集"]
    B["IMU (/camera/imu, /fixposition/corrimu @ 200Hz)"] --> D
    C["VRTK2 RTK (/fixposition/gnss1, gnss2 @ 5Hz)"] --> D
    D --> E["用于测试 VINS-Fusion / ORB-SLAM3 / IC-GVINS / R2-GVIO 类定位系统"]
```

## 源码运行时序图

**不适用**：仓库在固定提交 `3c225da` 下仅包含 `LICENSE` 与 `README.md` 两个文件（即论文摘要、传感器参数、rosbag 话题表与百度网盘数据集链接），未公开 R2-GVIO 的 C++/ROS 算法源码或可执行脚本。

## 工程实践

- **Rosbag 话题对接规范**：使用数据集测试自研或第三方 GVIO 系统时，须对齐以下话题与频率：左/右目图像 `/camera/infra1/image_rect_raw` 与 `/camera/infra2/image_rect_raw`（`sensor_msgs/Image`，30 Hz）、D455 IMU `/camera/imu`（`sensor_msgs/Imu`，200 Hz）、VRTK2 校正 IMU `/fixposition/corrimu`（200 Hz）以及双天线 GNSS `/fixposition/gnss1` 与 `/fixposition/gnss2`（`sensor_msgs/NavSatFix`，5 Hz）。
- **外参、时钟与评估**：README 提及 50 μs 采样时间戳精度及室内外切换段，实验时需核对 D455 与 VRTK2 之间的外参标定与 GNSS 断续段坐标系对齐方法。

## 局限

- 本页是对固定提交 `3c225da` 的仓库全量核对，截至该提交仓库**未发布 R2-GVIO 估计器源码**，无法通过本仓库直接编译或复现论文表征的精度对比。
- 未下载百度网盘内的 rosbag 文件进行话题完整性或标定参数验证；仓库根目录 `LICENSE` 为 `AGPL-3.0`，但数据集本身的使用许可与引用要求请同时遵循 README 论文引用约定。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/JiangboSong251/R2-GVIO)
- [核对的 README](https://github.com/JiangboSong251/R2-GVIO/blob/3c225daf29e3b50e9c2aaecb3bb71d25ad84d475/README.md)
- [LICENSE](https://github.com/JiangboSong251/R2-GVIO/blob/3c225daf29e3b50e9c2aaecb3bb71d25ad84d475/LICENSE)
- [档案与版本信息](../../sources/repos/repo-jiangbosong251-r2-gvio.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
