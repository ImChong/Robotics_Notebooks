---
type: entity
status: complete
project_id: repo-weisongwen-urbanloco
updated: '2026-12-10'
tags:
- repo
- github
summary: weisongwen/UrbanLoco 的仓库级技术解析；记录其 ICRA 2020 旧金山/香港城市多传感器定位建图数据集的 rosbag 话题规范、标定目录及 KML 导出辅助脚本。
code: https://github.com/weisongwen/UrbanLoco
repository_owner: weisongwen
original:
- ../../sources/repos/repo-weisongwen-urbanloco.md
sources:
- ../../sources/repos/repo-weisongwen-urbanloco.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# UrbanLoco 仓库详情 | weisongwen/UrbanLoco

## 一句话定义

`weisongwen/UrbanLoco` 是 ICRA 2020 高密度城市自动驾驶建图与定位全传感器数据集（13 条旧金山与香港轨迹、超 40 km）的官方仓库，提供标定参数、rosbag 下载索引以及用于导出 KML 轨迹的 ROS 1 Python 辅助脚本。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| GNSS | Global Navigation Satellite System | 城市峡谷中易受多径与遮挡影响、需要与 LiDAR/IMU 融合的卫星导航测量 |
| SPAN-CPT | Synchronized Position Attitude Navigation - Compact | NovAtel 紧耦合 GNSS/INS 组合导航真值系统（发布 `/novatel_data/inspvax` 与 `bestpos`） |
| IMU | Inertial Measurement Unit | 数据集通过 `/imu_raw` 话题提供的惯性测量单元数据流 |
| KML | Keyhole Markup Language | `spancpt2kml.py` 与 `ublox2kml.py` 导出轨迹供地图可视化的 XML 地理标注格式 |

## 为什么重要

高楼林立的城市峡谷（如香港街区与旧金山唐人街、市场街）同时对所有定位模态施加挑战：密集动态车辆干扰 LiDAR/视觉匹配、高楼遮挡与反射导致 GNSS 多径跳变、低速/长直路使 IMU 产生漂移。`UrbanLoco` 在真实城市道路上同步录制了 LiDAR、环视相机（含香港序列鱼眼相机）、IMU、消费级 u-blox GNSS 与高精度 SPAN-CPT 基准，长期被 LiDAR-Inertial-GNSS 紧耦合与因子图定位算法用作困难城市退化测试集。

## 核心机制与资料入口

核对 `README.md`、`script/spancpt2kml.py`、`script/ublox2kml.py` 及仓库目录结构，资源组织如下：

1. **双城市多场景数据集索引（`README.md`）**：旧金山（CA）7 条轨迹包括 `CABayBridge`（44.6 GB）、`CAMarketStreet`（60.6 GB）、`CARussianHill`（67.2 GB）、`CAChinaTown`（54.3 GB）、`CAColiTower`（9.73 GB）、`CALombardStreet`（9.83 GB）与 `CAGoldenBridge`（40.1 GB）；香港（HK）6 条轨迹涵盖多个典型城区路段，提供 Dropbox 与百度网盘分卷下载。
2. **多传感器内参/外参标定文件（`calibration_CA/` & `calibration_HK/`）**：随仓提供旧金山 `calibration_CA.txt` 及香港 `Fisheye_camera_intrinsic.yaml`、`camera_intrinsic.yaml`、`extrinsic.yaml`。
3. **ROS 1 轨迹转 KML 脚本（`script/spancpt2kml.py` & `script/ublox2kml.py`）**：两个独立 Python 2 ROS 节点分别订阅 `/novatel_data/bestpos`（`novatel_msgs/BESTPOS`）与 `/gnss`（`sensor_msgs/NavSatFix`），累积经纬度后使用 `pykml` 与 `lxml` 生成并写出 KML 轨迹文件（`ublox.kml` 等）。

### 项目流程

```mermaid
flowchart LR
    A["下载 CA / HK Rosbag (Dropbox / Baidu)"] --> B["加载 calibration_CA / calibration_HK 内外参"]
    A --> C["rosbag play 回放 /rslidar_points, /imu_raw, /ublox_node/fix, camera_array"]
    C --> D["接入 SLAM / GVIO / LiDAR-Inertial 算法评测"]
    C --> E["spancpt2kml.py / ublox2kml.py 订阅 GNSS 话题导出 .kml"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Bag as "rosbag play (UrbanLoco)"
    participant Span as "spancpt2kml.py (spancpt2kml)"
    participant Ubx as "ublox2kml.py (pullh2kml_eval)"
    participant Out as "KML 输出 (pykml / lxml)"

    Bag->>Span: 发布 /novatel_data/bestpos (novatel_msgs/BESTPOS)
    Span->>Span: callcptBestPos_llh() 缓存 lat_ / lon_ 与 GPS_Week_Second
    Bag->>Ubx: 发布 /gnss (sensor_msgs/NavSatFix)
    Ubx->>Ubx: callublox_llh() 缓存 lat_ / lon_ 与 stamp
    loop 定时轮询 (rospy.Rate(0.002))
        Span->>Out: 构造 KML.Folder 序列化写盘
        Ubx->>Out: 构造 KML.Folder 写出 ublox.kml
    end
```

图依据：`README.md`、`script/spancpt2kml.py` 与 `script/ublox2kml.py`。

## 工程实践

- **脚本运行时兼容注意**：`script/spancpt2kml.py` 与 `script/ublox2kml.py` 使用 Python 2 语法（如 `print '...'` 无括号）与 ROS 1 `rospy`，且 `spancpt2kml.py` 依赖 `novatel_msgs`、`pykml` 与 `lxml`；在 Python 3 / ROS 2 环境下运行前需改写语法或转用常规 ROS 2 `rosbags` 解析库；此外脚本中的 `rospy.Rate(0.002)`（500 秒周期）和硬编码话题 `/gnss` 与 README 记录的 `/ublox_node/fix` 存在差异，回放时需按实际 bag 话题重映射。
- **传感器对齐与标定**：旧金山与香港两组采车传感器配置不同（香港序列配备鱼眼相机），评估轨迹前需按对应城市目录核对外参、时间同步与 SPAN-CPT 真值坐标系。

## 局限

- 本页是对固定提交 `1c59f12` 的仓库文档与辅助脚本静态核对，未下载数十 GB 规模的外部 rosbag 文件，也未启动 ROS 1 回放验证话题消息或标定精度。
- 仓库根目录无全局 `LICENSE` 文件（仅 `script/spancpt2kml.py` 文件头标注 `GPLv3`，`README.md` 说明欢迎提交定位算法成果）；使用数据集及脚本前须遵循论文引用及原作者发布条款。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/weisongwen/UrbanLoco)
- [核对的 README](https://github.com/weisongwen/UrbanLoco/blob/1c59f12794f6d2252779a3fd240358c2cc0f3099/README.md)
- [script/spancpt2kml.py](https://github.com/weisongwen/UrbanLoco/blob/1c59f12794f6d2252779a3fd240358c2cc0f3099/script/spancpt2kml.py)
- [script/ublox2kml.py](https://github.com/weisongwen/UrbanLoco/blob/1c59f12794f6d2252779a3fd240358c2cc0f3099/script/ublox2kml.py)
- [档案与版本信息](../../sources/repos/repo-weisongwen-urbanloco.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
