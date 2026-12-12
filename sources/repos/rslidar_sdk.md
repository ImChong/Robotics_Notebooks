# rslidar_sdk

> 来源归档（国内具身开源全景）

- **标题：** rslidar_sdk
- **类型：** repo
- **机构：** 速腾聚创
- **链接：** https://github.com/RoboSense-LiDAR/rslidar_sdk
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 速腾聚创 开源项目 rslidar_sdk（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-rslidar-sdk.md`](../../wiki/entities/cn-os-rslidar-sdk.md)

## 开源状态

- **固定提交的许可范围：** 根目录 BSD 3-Clause；rs_driver 子模块单独锁定版本。

## 对 wiki 的映射

- [wiki/entities/cn-os-rslidar-sdk.md](../../wiki/entities/cn-os-rslidar-sdk.md)

## 一手资料核对

- **固定快照：** [`8b4b4b7f`](https://github.com/RoboSense-LiDAR/rslidar_sdk/tree/8b4b4b7ff910799260347821084c59e1c73d50d5)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/RoboSense-LiDAR/rslidar_sdk/blob/8b4b4b7ff910799260347821084c59e1c73d50d5/README.md)
- [`node/rslidar_sdk_node.cpp`](https://github.com/RoboSense-LiDAR/rslidar_sdk/blob/8b4b4b7ff910799260347821084c59e1c73d50d5/node/rslidar_sdk_node.cpp)
- [`src/source/source_driver.hpp`](https://github.com/RoboSense-LiDAR/rslidar_sdk/blob/8b4b4b7ff910799260347821084c59e1c73d50d5/src/source/source_driver.hpp)
- [`config/config.yaml`](https://github.com/RoboSense-LiDAR/rslidar_sdk/blob/8b4b4b7ff910799260347821084c59e1c73d50d5/config/config.yaml)
- [`src/manager/node_manager.cpp`](https://github.com/RoboSense-LiDAR/rslidar_sdk/blob/8b4b4b7ff910799260347821084c59e1c73d50d5/src/manager/node_manager.cpp)
- [`.gitmodules`](https://github.com/RoboSense-LiDAR/rslidar_sdk/blob/8b4b4b7ff910799260347821084c59e1c73d50d5/.gitmodules)
- [`launch/start.py`](https://github.com/RoboSense-LiDAR/rslidar_sdk/blob/8b4b4b7ff910799260347821084c59e1c73d50d5/launch/start.py)
- [`src/source/source_pointcloud_ros.hpp`](https://github.com/RoboSense-LiDAR/rslidar_sdk/blob/8b4b4b7ff910799260347821084c59e1c73d50d5/src/source/source_pointcloud_ros.hpp)
- [`LICENSE`](https://github.com/RoboSense-LiDAR/rslidar_sdk/blob/8b4b4b7ff910799260347821084c59e1c73d50d5/LICENSE)

- **源码要点：** 节点读取 YAML 并构建管理器，驱动源把完成的帧交给上层目标端发布。 源码中 ROS 目标端独立于驱动源；.gitmodules 指向 src/rs_driver，该快照锁在 897b14d3；不能用单独的 rs_driver 仓库代替本 ROS 适配。
- **验证边界：** 仅是雷达接入，点云不自带可验证的定位质量；上游 rs_driver 依赖版本也需锁定。
