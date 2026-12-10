# UCR-Robotics/Citrus-Farm-Dataset：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/UCR-Robotics/Citrus-Farm-Dataset
- **入库日期：** 2026-12-10
- **核对范围：** 已通读该提交的 `README.md`、`LICENSE`、`docs/about.md`、`docs/calibration.md`、`docs/download.md`、`docs/index.md`、`docs/sequence.md`、`docs/tools.md` 以及 `scripts/download_citrusfarm.py`、`scripts/bag2files.py`、`scripts/gen_dataset_file_list.py`、`scripts/imu_filter.py`。
- **通读：** 已完成
- **核对的提交：** `e1d1d5b218b34f36891671585708a062e369de9b`
- **README：** https://github.com/UCR-Robotics/Citrus-Farm-Dataset/blob/e1d1d5b218b34f36891671585708a062e369de9b/README.md
- **维护方短描述：** IROS/ISVC 2023: Multimodal Dataset for Localization, Mapping and Crop Monitoring in Citrus Tree Farms
- **核对结论：** 该仓库为加州大学河滨分校（UCR）ARCS Lab 发布的 CitrusFarm 多模态农业机器人数据集主页与配套工具库，基于 Clearpath Jackal 轮式移动平台采集了 3 片柑橘园共 7 个序列（总时长 1.7 小时、里程 7.5 km、数据量 1.3 TB），覆盖单目黑白、热成像、立体 RGB、深度、红绿近红外（R-G-NIR）、Velodyne 激光雷达、Microstrain IMU、轮式里程计与 GPS-RTK 等 9 种感知模态。仓库在 `docs/` 中完整记录了传感器话题与 ROS bag 分块规则（按 4 GB 切分并以 `adk`/`base`/`blackfly`/`mapir`/`odom`/`zed` 前缀归类）、Kalibr 与 ACFR `cam_lidar_calibration` 标定流程及 WGS84 真值轨迹说明。`scripts/` 提供从 AWS S3 下载并校验 MD5 的 `download_citrusfarm.py`、将 rosbag 提取为 JPG/PCD/CSV 的 `bag2files.py`、生成校验清单的 `gen_dataset_file_list.py` 以及针对 IMU 时间戳去重的 ROS1 卡尔曼滤波节点 `imu_filter.py`；仓库根目录声明采用 CC BY-SA 4.0 许可。

## 核对的源码与文档入口

- [docs/download.md](https://github.com/UCR-Robotics/Citrus-Farm-Dataset/blob/e1d1d5b218b34f36891671585708a062e369de9b/docs/download.md)
- [docs/calibration.md](https://github.com/UCR-Robotics/Citrus-Farm-Dataset/blob/e1d1d5b218b34f36891671585708a062e369de9b/docs/calibration.md)
- [scripts/download_citrusfarm.py](https://github.com/UCR-Robotics/Citrus-Farm-Dataset/blob/e1d1d5b218b34f36891671585708a062e369de9b/scripts/download_citrusfarm.py)
- [scripts/bag2files.py](https://github.com/UCR-Robotics/Citrus-Farm-Dataset/blob/e1d1d5b218b34f36891671585708a062e369de9b/scripts/bag2files.py)
- [scripts/imu_filter.py](https://github.com/UCR-Robotics/Citrus-Farm-Dataset/blob/e1d1d5b218b34f36891671585708a062e369de9b/scripts/imu_filter.py)
