# OrbbecSDK_v2

> 来源归档（国内具身开源全景）

- **标题：** OrbbecSDK_v2
- **类型：** repo
- **机构：** 奥比中光
- **链接：** https://github.com/orbbec/OrbbecSDK_v2
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 奥比中光 开源项目 OrbbecSDK_v2（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-orbbecsdk-v2.md`](../../wiki/entities/cn-os-orbbecsdk-v2.md)

## 开源状态

- **已开源**：公开仓库（以 README 与 release 为准）。

## 对 wiki 的映射

- [wiki/entities/cn-os-orbbecsdk-v2.md](../../wiki/entities/cn-os-orbbecsdk-v2.md)

## 一手资料核对

- **通读：** 已完成
- 核对日期：2026-12-12。
- 固定快照：[`f5d5993`](https://github.com/orbbec/OrbbecSDK_v2/tree/f5d5993)。归档通读范围为仓库 README 与以下公开示例/接口文件，不是对整个仓库或外部依赖的审计。
- [`README.md`](https://github.com/orbbec/OrbbecSDK_v2/blob/f5d5993/README.md)
- [`examples/0.basic.quick_start/quick_start.cpp`](https://github.com/orbbec/OrbbecSDK_v2/blob/f5d5993/examples/0.basic.quick_start/quick_start.cpp)
- [`examples/utils/utils_opencv.cpp`](https://github.com/orbbec/OrbbecSDK_v2/blob/f5d5993/examples/utils/utils_opencv.cpp)

- 结论：公开 C/C++ SDK 将传感器输出组织为帧流和帧集。C++ quick start 调用 `ob::Pipeline` 启动、等待帧集，再交给 OpenCV 窗口显示。
- 验证边界：显示窗口是采集冒烟测试，不验证 RGB–深度配准、设备时钟或机械臂外参。 本次未启动仿真或连接硬件。
