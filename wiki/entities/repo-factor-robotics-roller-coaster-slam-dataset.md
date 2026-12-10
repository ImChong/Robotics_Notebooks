---
type: entity
status: complete
project_id: repo-factor-robotics-roller-coaster-slam-dataset
updated: '2026-12-10'
tags:
- repo
- github
summary: Factor-Robotics/Roller-Coaster-SLAM-Dataset 的独立仓库级详情；面向过山车高动态运动与剧烈视角变化场景的双目-惯性 SLAM 数据集发布页与采集规范文档。
code: https://github.com/Factor-Robotics/Roller-Coaster-SLAM-Dataset
repository_owner: Factor-Robotics
original:
- ../../sources/repos/repo-factor-robotics-roller-coaster-slam-dataset.md
sources:
- ../../sources/repos/repo-factor-robotics-roller-coaster-slam-dataset.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# Roller-Coaster-SLAM-Dataset 仓库详情 | Factor-Robotics/Roller-Coaster-SLAM-Dataset

## 一句话定义

`Factor-Robotics/Roller-Coaster-SLAM-Dataset` 是面向高动态、强加速度、多遮挡与大俯仰翻滚运动场景的开源双目-惯性 SLAM 数据集仓库，发布基于 OAK-D Pro W 与 BMI270 IMU 录制的 rosbag 序列及采集标定指南。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| SLAM | Simultaneous Localization and Mapping | 同步定位与建图，本数据集旨在评测高机动工况下的鲁棒性 |
| IMU | Inertial Measurement Unit | 惯性测量单元，数据序列内置 100 Hz BMI270 加速度计与陀螺仪读数 |
| POV | Point of View | 第一人称视角，文档对比了普通 POV 视频与带标定/同步信息的 SLAM 序列差异 |
| GPS | Global Positioning System | 全球定位系统，文档中作为动作相机常见融合传感器之一提及 |

## 为什么重要

常规地面或室内机器人 SLAM 数据集运动平缓、重力方向变化有限，难以暴露状态估计器在高过载、快速翻滚、隧道光照剧变与动态前景（乘客/轨道结构）下的退化问题。过山车轨道具有高动态重复工况，为测试 VIO/VI-SLAM 初始化、外参稳定性、IMU 饱和鲁棒性与回环检测提供了极端测试平台。

## 核心机制与资料入口

- **序列目录与传感器规格**：当前核对提交包含两条迪士尼过山车实测序列（`Seven Dwarfs Mine Train/README.md` 对应 `seven_dwarfs_2023-12-06`，`TRON Lightcycle Power Run/README.md` 对应 `tron_2023-12-06`），均采用 `OAK-D Pro W` 采集：
  - 双目图像：`640×400 @ 30 FPS`；
  - 惯性测量：`BMI270 @ 100 Hz`，附明确 Allan 方差噪声密度与随机游走参数（`accelerometer_noise_density: 0.01`、`gyroscope_noise_density: 0.001` 等）；
  - 标定与发布格式：以 `rosbag` 打包并通过网盘外链下载，内含 `camera_info` 与 `tf_static` 标定话题，两条序列起止上下车站台均不重合（`Same Boarding and Alighting points: False`）。
- **采集与贡献指南（`README.md`）**：梳理了面向 GoPro（配合 `gopro_ros` 与 `OpenICC`）及 OAK 双目相机的硬件选型、全局快门与时间同步要求以及游乐设施安全固定规范。

### 数据组织流程

```mermaid
flowchart LR
    Rig["OAK-D Pro W (双目 640x400@30Hz + BMI270 IMU@100Hz)"] -->|"rosbag 录制 (含 camera_info / tf_static)"| Bag["外部网盘 rosbag 数据序列"]
    Bag -->|"下载并播放至 VIO / SLAM 评测管线"| Eval["轨迹估计与失败/回环分析"]
```

## 源码运行时序图

**不适用**：本仓库为纯数据集索引与数据采集说明仓库（仅包含 3 份 `README.md`、`LICENSE` 与 2 张序列预览图），不包含 SLAM 算法实现、ROS 节点或数据处理脚本。

## 工程实践

- **时间偏置处理**：两条序列的文档均明确标注由于驱动问题，IMU 时间戳存在约 `0.01 ms` 的偏置（offset），评测紧耦合 VIO 算法时应注意开启在线时间偏置估计或标定补偿。
- **回环与真值边界**：两条序列明确标记上下车地点不同（`False`），且未见仓库内附带外部高精度 RTK/动作捕捉轨迹真值文件，评估定位精度时需结合序列起点/终点或一致性指标核对。
- **合规与安全提示**：在公共游乐设施采集数据时须遵守园方固定与安全规范。

## 局限

- 本页基于固定提交 `c94bdba99030` 的全部仓库文档静态核对，未从外部网盘下载 `rosbag` 实体文件，也未验证其中的话题完整性、图像质量或时间同步精度。
- 仓库采用 `CC0-1.0` 许可放弃著作权，外链数据文件在下载使用前仍需确认原始存储链接的可访问性。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/Factor-Robotics/Roller-Coaster-SLAM-Dataset)
- [核对的 README](https://github.com/Factor-Robotics/Roller-Coaster-SLAM-Dataset/blob/c94bdba990302493715c30f8a7850d91fcb1d4eb/README.md)
- [Seven Dwarfs Mine Train 序列说明](https://github.com/Factor-Robotics/Roller-Coaster-SLAM-Dataset/blob/c94bdba990302493715c30f8a7850d91fcb1d4eb/Seven%20Dwarfs%20Mine%20Train/README.md)
- [TRON Lightcycle Power Run 序列说明](https://github.com/Factor-Robotics/Roller-Coaster-SLAM-Dataset/blob/c94bdba990302493715c30f8a7850d91fcb1d4eb/TRON%20Lightcycle%20Power%20Run/README.md)
- [档案与版本信息](../../sources/repos/repo-factor-robotics-roller-coaster-slam-dataset.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
