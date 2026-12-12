# mecheye_ros2_interface

> 来源归档（国内具身开源全景）

- **标题：** mecheye_ros2_interface
- **类型：** repo
- **机构：** 梅卡曼德
- **链接：** https://github.com/MechMindRobotics/mecheye_ros2_interface
- **分类：** 工程与工具
- **入库日期：** 2026-09-06
- **一句话说明：** 梅卡曼德 开源项目 mecheye_ros2_interface（工程与工具），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-mecheye-ros2-interface.md`](../../wiki/entities/cn-os-mecheye-ros2-interface.md)

## 开源状态

- **已开源**：公开仓库（以 README 与 release 为准）。

## 对 wiki 的映射

- [wiki/entities/cn-os-mecheye-ros2-interface.md](../../wiki/entities/cn-os-mecheye-ros2-interface.md)

## 一手资料核对

- **通读：** 已完成
- 核对日期：2026-12-12。
- 固定快照：[`0123b8b`](https://github.com/MechMindRobotics/mecheye_ros2_interface/tree/0123b8b)。归档通读范围为仓库 README 与以下公开示例/接口文件，不是对整个仓库或外部依赖的审计。
- [`LICENSE`](https://github.com/MechMindRobotics/mecheye_ros2_interface/blob/0123b8b/LICENSE)
- [`README.md`](https://github.com/MechMindRobotics/mecheye_ros2_interface/blob/0123b8b/README.md)
- [`launch/start_camera.py`](https://github.com/MechMindRobotics/mecheye_ros2_interface/blob/0123b8b/launch/start_camera.py)
- [`src/MechMindCamera.cpp`](https://github.com/MechMindRobotics/mecheye_ros2_interface/blob/0123b8b/src/MechMindCamera.cpp)
- [`src/main.cpp`](https://github.com/MechMindRobotics/mecheye_ros2_interface/blob/0123b8b/src/main.cpp)

- 结论：ROS 2 封装从启动参数取得相机信息，经厂商 API 采集后对外提供服务及 ROS 图像/点云。扫描采集不是持续高频的视频流。
- 验证边界：未启用实机验证；ROS 话题与回调本身不能证明深度、外参或同步精度。 本次未启动仿真或连接硬件。
