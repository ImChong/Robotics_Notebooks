# weisongwen/UrbanLoco：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/weisongwen/UrbanLoco
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `1c59f12794f6d2252779a3fd240358c2cc0f3099` 下的 `README.md`、`script/spancpt2kml.py`、`script/ublox2kml.py` 以及目录树中的 `calibration_CA/`、`calibration_HK/` 标定文件列表。
- **通读：** 已完成
- **核对的提交：** `1c59f12794f6d2252779a3fd240358c2cc0f3099`
- **README：** https://github.com/weisongwen/UrbanLoco/blob/1c59f12794f6d2252779a3fd240358c2cc0f3099/README.md
- **维护方短描述：** UrbanLoco: A Full Sensor Suite Dataset for Mapping and Localization in Urban Scenes
- **文档段落：** 数据入口说明
- **核对结论：** `weisongwen/UrbanLoco` 是 ICRA 2020 城市自动驾驶建图与定位全传感器数据集论文的官方仓库，收录了旧金山（CA，7 条轨迹）与香港（HK，6 条轨迹）共 13 条、总里程超 40 公里的城市场景 rosbag 下载入口（Dropbox 与百度网盘）及相机/LiDAR/IMU 标定文件（`calibration_CA/`、`calibration_HK/`）。数据集涵盖高楼峡谷、大桥、隧道、急转弯与密集动态目标等退化场景，传感器套件包括三维激光雷达（`/rslidar_points`）、6 路相机（`camera_array/cam0..5/image_raw/compressed`）、IMU（`/imu_raw`）、u-blox GNSS（`/ublox_node/fix`）以及 SPAN-CPT 组合导航真值（`/novatel_data/inspvax` / `bestpos`）。仓库内仅附带两个 ROS 1 / Python 2 辅助脚本 `script/spancpt2kml.py`（GPLv3 头部声明）与 `script/ublox2kml.py`，用于订阅 GNSS/SPAN-CPT 话题并借助 `pykml` 与 `lxml` 生成 `.kml` 轨迹文件；仓库根目录未提供顶层 `LICENSE` 文件。

## 已核对的关键文件

- [README.md](https://github.com/weisongwen/UrbanLoco/blob/1c59f12794f6d2252779a3fd240358c2cc0f3099/README.md)
- [script/spancpt2kml.py](https://github.com/weisongwen/UrbanLoco/blob/1c59f12794f6d2252779a3fd240358c2cc0f3099/script/spancpt2kml.py)
- [script/ublox2kml.py](https://github.com/weisongwen/UrbanLoco/blob/1c59f12794f6d2252779a3fd240358c2cc0f3099/script/ublox2kml.py)
