# HesaiLidar_ROS_2.0

> 来源归档（国内具身开源全景）

- **标题：** HesaiLidar_ROS_2.0
- **类型：** repo
- **机构：** 禾赛科技
- **链接：** https://github.com/HesaiTechnology/HesaiLidar_ROS_2.0
- **分类：** 工程与工具
- **入库日期：** 2026-09-06
- **一句话说明：** 禾赛科技 开源项目 HesaiLidar_ROS_2.0（工程与工具），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-hesailidar-ros-2-0.md`](../../wiki/entities/cn-os-hesailidar-ros-2-0.md)

## 开源状态

- **固定提交的许可范围：** Hesai 代码用修改版 BSD 条款；第三方组件的说明与 SDK 子模块单列。

## 对 wiki 的映射

- [wiki/entities/cn-os-hesailidar-ros-2-0.md](../../wiki/entities/cn-os-hesailidar-ros-2-0.md)

## 一手资料核对

- **固定快照：** [`3d54078a`](https://github.com/HesaiTechnology/HesaiLidar_ROS_2.0/tree/3d54078a3d770004ef30ec2cacc26673f4172b22)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/HesaiTechnology/HesaiLidar_ROS_2.0/blob/3d54078a3d770004ef30ec2cacc26673f4172b22/README.md)
- [`src/manager/source_driver_ros2.hpp`](https://github.com/HesaiTechnology/HesaiLidar_ROS_2.0/blob/3d54078a3d770004ef30ec2cacc26673f4172b22/src/manager/source_driver_ros2.hpp)
- [`.gitmodules`](https://github.com/HesaiTechnology/HesaiLidar_ROS_2.0/blob/3d54078a3d770004ef30ec2cacc26673f4172b22/.gitmodules)
- [`node/hesai_ros_driver_node.cc`](https://github.com/HesaiTechnology/HesaiLidar_ROS_2.0/blob/3d54078a3d770004ef30ec2cacc26673f4172b22/node/hesai_ros_driver_node.cc)
- [`config/config.yaml`](https://github.com/HesaiTechnology/HesaiLidar_ROS_2.0/blob/3d54078a3d770004ef30ec2cacc26673f4172b22/config/config.yaml)
- [`launch/start.py`](https://github.com/HesaiTechnology/HesaiLidar_ROS_2.0/blob/3d54078a3d770004ef30ec2cacc26673f4172b22/launch/start.py)
- [`src/manager/node_manager.cc`](https://github.com/HesaiTechnology/HesaiLidar_ROS_2.0/blob/3d54078a3d770004ef30ec2cacc26673f4172b22/src/manager/node_manager.cc)
- [`LICENSE`](https://github.com/HesaiTechnology/HesaiLidar_ROS_2.0/blob/3d54078a3d770004ef30ec2cacc26673f4172b22/LICENSE)

- **源码要点：** 节点按配置初始化传感器源；帧回调从 SDK 获取解码结果，再由 ROS 适配代码构建点云消息。 该驱动树的 SDK gitlink 指向 357ff14c，不是旧图注所引用的另一快照；本页验证 ROS 封装，不将子模块内部线程或解码过程当作当前快照已核实行为。
- **验证边界：** 不提供建图、里程计或无损传输保证；点云时标语义还受 SDK、设备与配置影响。
