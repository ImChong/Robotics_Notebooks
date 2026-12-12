# pika_ros

> 来源归档（国内具身开源全景）

- **标题：** pika_ros
- **类型：** repo
- **机构：** 松灵机器人
- **链接：** https://github.com/agilexrobotics/pika_ros
- **分类：** 遥操作与数据采集
- **入库日期：** 2026-09-06
- **一句话说明：** 松灵机器人 开源项目 pika_ros（遥操作与数据采集），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-pika-ros.md`](../../wiki/entities/cn-os-pika-ros.md)

## 开源状态

- **固定提交的许可范围：** 根目录 BSD 3-Clause，归属文本包含 Tixiao Shan；两个子模块另查。

## 对 wiki 的映射

- [wiki/entities/cn-os-pika-ros.md](../../wiki/entities/cn-os-pika-ros.md)

## 一手资料核对

- **固定快照：** [`1ec77880`](https://github.com/agilexrobotics/pika_ros/tree/1ec77880011af608f7f6af8d3c0e7c163b300984)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/README.md)
- [`scripts/start_single_sensor.bash`](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/scripts/start_single_sensor.bash)
- [`src/sensor_tools/launch/open_single_sensor.launch`](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/src/sensor_tools/launch/open_single_sensor.launch)
- [`src/sensor_tools/src/serial_gripper_imu.cpp`](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/src/sensor_tools/src/serial_gripper_imu.cpp)
- [`src/sensor_tools/scripts/usb_camera.py`](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/src/sensor_tools/scripts/usb_camera.py)
- [`.gitmodules`](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/.gitmodules)
- [`LICENSE`](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/LICENSE)

- **源码要点：** 单设备 launch 启动串口处理和 USB 相机节点；相机从 ROS 参数取得设备及尺寸，向图像话题发布，串口帧由 C++ 节点处理。
- **验证边界：** 不代表 ROS 2 支持、同步精度或可直接训练的示范质量；子模块和设备固件另查。
