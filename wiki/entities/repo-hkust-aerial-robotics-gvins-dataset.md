---
type: entity
status: complete
project_id: repo-hkust-aerial-robotics-gvins-dataset
updated: '2026-12-10'
tags:
- repo
- github
summary: HKUST-Aerial-Robotics/GVINS-Dataset 的独立仓库级详情；梳理 VI-Sensor 与 ZED-F9P PPS 硬件时间同步数据集结构、gvins_dataset_toolkit C++ 导出工具链及 CC-BY-NC-SA-4.0 / GPLv3 许可边界。
code: https://github.com/HKUST-Aerial-Robotics/GVINS-Dataset
repository_owner: HKUST-Aerial-Robotics
original:
- ../../sources/repos/repo-hkust-aerial-robotics-gvins-dataset.md
sources:
- ../../sources/repos/repo-hkust-aerial-robotics-gvins-dataset.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# GVINS-Dataset 仓库详情 | HKUST-Aerial-Robotics/GVINS-Dataset

## 一句话定义

`HKUST-Aerial-Robotics/GVINS-Dataset` 是专为 GNSS-视觉-惯性紧耦合融合系统（GVINS）提供的硬件同步多传感器开源数据集（含标定参数与 rosbag 数据导出工具）。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| GNSS | Global Navigation Satellite System | 全球导航卫星系统（覆盖 GPS/Galileo/BeiDou/GLONASS 原始观测量） |
| PPS | Pulse Per Second | 秒脉冲信号，本数据集以 0.2Hz PPS 触发 VI-Sensor 外部中断实现全局-本地时钟对齐 |
| RTK | Real-Time Kinematic | 实时动态差分定位，u-blox ZED-F9P 接收 3km 外基准站 RTCM 流提供厘米级参考真值 |
| RINEX | Receiver Independent Exchange Format | 与接收机无关的 GNSS 标准交换格式，供 RTKLIB 等后处理软件读取 |

## 为什么重要

在室外长距离多传感器融合研究中，同步包含原始卫星伪距/多普勒观测量、高帧率双目图像与高频 IMU 数据的公开基准极为稀缺。该数据集不仅提供精确硬件外中断同步的多场景 rosbag（运动场、复杂混合环境、城市驾驶），还内置了向 RINEX 与 RTK CSV 转换的实用工具链。

## 核心机制与资料入口

仓库默认分支为 `main`，由硬件标定/星历文件、外部托管的 rosbag 链接与 ROS1 导出工具包三部分构成：

1. **硬件平台与时间同步机制**：
   - 视觉-惯性单元采用 **VI-Sensor**（双目 Aptina MT9V034，20Hz 发布 `/cam0/image_raw` 与 `/cam1/image_raw`；ADIS 16448 IMU，200Hz 发布 `/imu0`）。
   - GNSS 接收机采用 **u-blox ZED-F9P**（10Hz 输出原始观测量 `/ublox_driver/range_meas` 与 PVT 解 `/ublox_driver/receiver_pvt`，以及 GPS/Galileo/BeiDou/GLONASS 广播星历与电离层参数）。
   - 同步方案：ZED-F9P 以 1Hz 报告下次 PPS 时间信息（`/ublox_driver/time_pulse_info`），以 0.2Hz 发送 PPS 物理脉冲触发 VI-Sensor 外部中断，VI-Sensor 回传触发时刻的本地时间戳（`/external_trigger`），从而对齐全局 GNSS 时间与本地传感器时钟。
2. **数据内容与仓内标定资产**：
   - 三个公开序列已迁移至 Hugging Face 托管：`sports_field`（25 min / 22.0 GB）、`complex_environment`（32 min / 17.3 GB）与 `urban_driving`（41 min / 35.9 GB）。
   - 仓内 `data/visensor_parameters/` 提供 `imu.yaml`、`left_camera.yaml`、`right_camera.yaml`；`data/ephemeris_rinex/` 提供广播星历 RINEX 文件。
3. **ROS1 导出工具包（`toolkit/`）**：
   - `gvins_dataset_toolkit` 是基于 Catkin 与 `gnss_comm` 构建的 C++11 功能包（`toolkit/CMakeLists.txt`），编译产出两个可执行节点：`bag2rinex`（读取 `/ublox_driver/range_meas` 转为 RINEX 观测文件）与 `bag2rtk_solution`（读取 `/ublox_driver/receiver_pvt` 转为含 ECEF 坐标、ENU 速度及固定解状态的 CSV 文件）。

### 数据采集与处理流程

```mermaid
flowchart LR
    A["u-blox ZED-F9P (RTCM 差分 + 10Hz GNSS)"] -- "0.2Hz PPS 硬触发" --> B["VI-Sensor (20Hz 双目 + 200Hz IMU)"]
    A --> C["ROS1 rosbag 多话题录制"]
    B --> C
    C --> D["gvins_dataset_toolkit (bag2rinex / bag2rtk_solution)"]
    D --> E["RINEX 观测文件 (供 RTKLIB) / RTK 真值 CSV"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant User as "开发者 (rosrun gvins_dataset_toolkit)"
    participant Bag2Rnx as "bag2rinex.cpp (main)"
    participant Bag2Rtk as "bag2rtk_solution.cpp (main)"
    participant Rosbag as "rosbag::Bag / rosbag::View"
    participant GnssComm as "gnss_comm 库"

    User->>Bag2Rnx: 运行 bag2rinex (读取硬编码路径宏)
    Bag2Rnx->>Rosbag: parse_gnss_meas() 查询 "/ublox_driver/range_meas"
    loop 遍历 GnssMeasMsg
        Bag2Rnx->>GnssComm: msg2meas(obs_msg) 转为 ObsPtr
    end
    Bag2Rnx->>GnssComm: obs2rinex(OUTPUT_RINEX_FILEPATH, all_gnss_meas)

    User->>Bag2Rtk: 运行 bag2rtk_solution
    Bag2Rtk->>Rosbag: extract_rtk_states() 查询 "/ublox_driver/receiver_pvt"
    loop 遍历 GnssPVTSolnMsg
        Bag2Rtk->>GnssComm: msg2pvt(pvt_msg) & geo2ecef(pvt_lla)
    end
    Bag2Rtk->>Bag2Rtk: save_states() 写出 ECEF/ENU 与 fix_type CSV
```

> 图依据：`toolkit/CMakeLists.txt`、`toolkit/src/bag2rinex.cpp` 与 `toolkit/src/bag2rtk_solution.cpp` 源码。

## 工程实践

- **硬编码路径需先修改再编译**：`bag2rinex.cpp` 与 `bag2rtk_solution.cpp` 均在文件顶部通过 `#define INPUT_BAG_FILEPATH ""` 和 `#define OUTPUT_*_FILEPATH ""` 宏定义文件路径，运行 `catkin_make` 前须填入实际本地路径。
- **依赖 `gnss_comm` 与 ROS1**：`toolkit/package.xml` 显式依赖 `roscpp`、`rosbag` 与 `gnss_comm`，需将其置于同一个 Catkin 工作空间下联合编译。
- **许可条款区分**：根目录 `LICENSE` 规定数据集遵循 **CC-BY-NC-SA-4.0**（非商业使用、署名、相同方式共享），而 `toolkit/package.xml` 标注工具代码为 `GPLv3`。

## 局限

本文档是对上游提交 `3724cbd545` 的静态源码与数据集文档核对，并非本地 `catkin_make` 编译或 rosbag 数据完整性验证报告。未从 Hugging Face 下载 rosbag 大文件或实际运行 `bag2rinex`/`bag2rtk_solution`。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/HKUST-Aerial-Robotics/GVINS-Dataset)
- [核对的 README](https://github.com/HKUST-Aerial-Robotics/GVINS-Dataset/blob/3724cbd54550c2fe677e326b92ef5a396e1f8027/README.md)
- [数据集许可 CC-BY-NC-SA-4.0](https://github.com/HKUST-Aerial-Robotics/GVINS-Dataset/blob/3724cbd54550c2fe677e326b92ef5a396e1f8027/LICENSE)
- [Toolkit 构建配置 CMakeLists.txt](https://github.com/HKUST-Aerial-Robotics/GVINS-Dataset/blob/3724cbd54550c2fe677e326b92ef5a396e1f8027/toolkit/CMakeLists.txt)
- [RINEX 导出源码 bag2rinex.cpp](https://github.com/HKUST-Aerial-Robotics/GVINS-Dataset/blob/3724cbd54550c2fe677e326b92ef5a396e1f8027/toolkit/src/bag2rinex.cpp)
- [档案与版本信息](../../sources/repos/repo-hkust-aerial-robotics-gvins-dataset.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
