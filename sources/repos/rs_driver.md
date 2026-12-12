# rs_driver

> 来源归档（国内具身开源全景）

- **标题：** rs_driver
- **类型：** repo
- **机构：** 速腾聚创
- **链接：** https://github.com/RoboSense-LiDAR/rs_driver
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 速腾聚创 开源项目 rs_driver（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-rs-driver.md`](../../wiki/entities/cn-os-rs-driver.md)

## 开源状态

- **已开源**：公开仓库（以 README 与 release 为准）。

## 对 wiki 的映射

- [wiki/entities/cn-os-rs-driver.md](../../wiki/entities/cn-os-rs-driver.md)

## 一手资料核对

- **通读：** 已完成
- 核对日期：2026-12-12。
- 固定快照：[`897b14d`](https://github.com/RoboSense-LiDAR/rs_driver/tree/897b14d)。归档通读范围为仓库 README 与以下公开示例/接口文件，不是对整个仓库或外部依赖的审计。
- [`LICENSE`](https://github.com/RoboSense-LiDAR/rs_driver/blob/897b14d/LICENSE)
- [`README.md`](https://github.com/RoboSense-LiDAR/rs_driver/blob/897b14d/README.md)
- [`demo/demo_online.cpp`](https://github.com/RoboSense-LiDAR/rs_driver/blob/897b14d/demo/demo_online.cpp)

- 结论：独立 C++ 解码库把雷达包转为点云，`demo/demo_online.cpp` 展示参数、点云缓冲区回调以及异常回调的组合；不是 ROS 2 节点。
- 验证边界：本次重核在线示例与 README，不对内核收包率或多雷达时钟精度作保证。 本次未启动仿真或连接硬件。
