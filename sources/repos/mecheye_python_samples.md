# mecheye_python_samples

> 来源归档（国内具身开源全景）

- **标题：** mecheye_python_samples
- **类型：** repo
- **机构：** 梅卡曼德
- **链接：** https://github.com/MechMindRobotics/mecheye_python_samples
- **分类：** 数据采集/工具
- **入库日期：** 2026-09-06
- **一句话说明：** 梅卡曼德 开源项目 mecheye_python_samples（数据采集/工具），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-mecheye-python-samples.md`](../../wiki/entities/cn-os-mecheye-python-samples.md)

## 开源状态

- **已开源**：公开仓库（以 README 与 release 为准）。

## 对 wiki 的映射

- [wiki/entities/cn-os-mecheye-python-samples.md](../../wiki/entities/cn-os-mecheye-python-samples.md)

## 一手资料核对

- **通读：** 已完成
- 核对日期：2026-12-12。
- 固定快照：[`0b6a0b2`](https://github.com/MechMindRobotics/mecheye_python_samples/tree/0b6a0b2)。归档通读范围为仓库 README 与以下公开示例/接口文件，不是对整个仓库或外部依赖的审计。
- [`README.md`](https://github.com/MechMindRobotics/mecheye_python_samples/blob/0b6a0b2/README.md)
- [`area_scan_3d_camera/README.md`](https://github.com/MechMindRobotics/mecheye_python_samples/blob/0b6a0b2/area_scan_3d_camera/README.md)
- [`area_scan_3d_camera/basic/capture_point_cloud.py`](https://github.com/MechMindRobotics/mecheye_python_samples/blob/0b6a0b2/area_scan_3d_camera/basic/capture_point_cloud.py)
- [`area_scan_3d_camera/basic/connect_and_capture_images.py`](https://github.com/MechMindRobotics/mecheye_python_samples/blob/0b6a0b2/area_scan_3d_camera/basic/connect_and_capture_images.py)

- 结论：这是相机 SDK 的 Python 示例，不是传感器 SDK 实现。面阵相机文档将连接与 2D/3D 采集、点云保存拆为不同入口。
- 验证边界：公开的是示例代码；相机 SDK 二进制、兼容机型及运行时条件分别确认。 本次未启动仿真或连接硬件。
