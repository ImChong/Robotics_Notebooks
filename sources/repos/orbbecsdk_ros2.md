# OrbbecSDK_ROS2

> 来源归档（国内具身开源全景）

- **标题：** OrbbecSDK_ROS2
- **类型：** repo
- **机构：** 奥比中光
- **链接：** https://github.com/orbbec/OrbbecSDK_ROS2
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 奥比中光 开源项目 OrbbecSDK_ROS2（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-orbbecsdk-ros2.md`](../../wiki/entities/cn-os-orbbecsdk-ros2.md)

## 开源状态

- **固定提交的许可范围：** 根目录 Apache-2.0，相机固件和 SDK 依赖的条款另查。

## 对 wiki 的映射

- [wiki/entities/cn-os-orbbecsdk-ros2.md](../../wiki/entities/cn-os-orbbecsdk-ros2.md)

## 一手资料核对

- **固定快照：** [`c1534625`](https://github.com/orbbec/OrbbecSDK_ROS2/tree/c153462518ad674650bafa4464fda72c27ab797a)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.MD`](https://github.com/orbbec/OrbbecSDK_ROS2/blob/c153462518ad674650bafa4464fda72c27ab797a/README.MD)
- [`orbbec_camera/launch/gemini2.launch.py`](https://github.com/orbbec/OrbbecSDK_ROS2/blob/c153462518ad674650bafa4464fda72c27ab797a/orbbec_camera/launch/gemini2.launch.py)
- [`orbbec_camera/src/ob_camera_node_driver.cpp`](https://github.com/orbbec/OrbbecSDK_ROS2/blob/c153462518ad674650bafa4464fda72c27ab797a/orbbec_camera/src/ob_camera_node_driver.cpp)
- [`orbbec_camera/src/ob_camera_node.cpp`](https://github.com/orbbec/OrbbecSDK_ROS2/blob/c153462518ad674650bafa4464fda72c27ab797a/orbbec_camera/src/ob_camera_node.cpp)
- [`LICENSE`](https://github.com/orbbec/OrbbecSDK_ROS2/blob/c153462518ad674650bafa4464fda72c27ab797a/LICENSE)

- **源码要点：** 设备驱动根据选择条件打开相机；相机节点配置流并把 SDK 帧转为 ROS 图像与相机参数。
- **验证边界：** 不能由启动配置推出硬件同步精度或设备在满带宽下可持续运行。
