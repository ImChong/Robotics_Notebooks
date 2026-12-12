# HesaiLidar_SDK_2.0

> 来源归档（国内具身开源全景）

- **标题：** HesaiLidar_SDK_2.0
- **类型：** repo
- **机构：** 禾赛科技
- **链接：** https://github.com/HesaiTechnology/HesaiLidar_SDK_2.0
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 禾赛科技 开源项目 HesaiLidar_SDK_2.0（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-hesailidar-sdk-2-0.md`](../../wiki/entities/cn-os-hesailidar-sdk-2-0.md)

## 开源状态

- **已开源**：公开仓库（以 README 与 release 为准）。

## 对 wiki 的映射

- [wiki/entities/cn-os-hesailidar-sdk-2-0.md](../../wiki/entities/cn-os-hesailidar-sdk-2-0.md)

## 一手资料核对

- **通读：** 已完成
- 核对日期：2026-12-12。
- 固定快照：[`fbcd94a`](https://github.com/HesaiTechnology/HesaiLidar_SDK_2.0/tree/fbcd94a)。归档通读范围为仓库 README 与以下公开示例/接口文件，不是对整个仓库或外部依赖的审计。
- [`LICENSE`](https://github.com/HesaiTechnology/HesaiLidar_SDK_2.0/blob/fbcd94a/LICENSE)
- [`README.md`](https://github.com/HesaiTechnology/HesaiLidar_SDK_2.0/blob/fbcd94a/README.md)
- [`driver/hesai_lidar_sdk.hpp`](https://github.com/HesaiTechnology/HesaiLidar_SDK_2.0/blob/fbcd94a/driver/hesai_lidar_sdk.hpp)
- [`libhesai/Lidar/lidar.h`](https://github.com/HesaiTechnology/HesaiLidar_SDK_2.0/blob/fbcd94a/libhesai/Lidar/lidar.h)
- [`test/test.cc`](https://github.com/HesaiTechnology/HesaiLidar_SDK_2.0/blob/fbcd94a/test/test.cc)

- 结论：SDK 可接收在线 UDP 或回放 PCAP。示例在初始化后、启动前注册点云等回调；回调面向解码完成的帧，不是原始 UDP 包。
- 验证边界：回放成功不验证网卡丢包、真机时间同步或整机外参。 本次未启动仿真或连接硬件。
