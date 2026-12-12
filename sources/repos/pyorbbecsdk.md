# pyorbbecsdk

> 来源归档（国内具身开源全景）

- **标题：** pyorbbecsdk
- **类型：** repo
- **机构：** 奥比中光
- **链接：** https://github.com/orbbec/pyorbbecsdk
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 奥比中光 开源项目 pyorbbecsdk（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-pyorbbecsdk.md`](../../wiki/entities/cn-os-pyorbbecsdk.md)

## 开源状态

- **已开源**：公开仓库（以 README 与 release 为准）。

## 对 wiki 的映射

- [wiki/entities/cn-os-pyorbbecsdk.md](../../wiki/entities/cn-os-pyorbbecsdk.md)

## 一手资料核对

- **通读：** 已完成
- 核对日期：2026-12-12。
- 固定快照：[`68cdfa1`](https://github.com/orbbec/pyorbbecsdk/tree/68cdfa1)。归档通读范围为仓库 README 与以下公开示例/接口文件，不是对整个仓库或外部依赖的审计。
- [`LICENSE`](https://github.com/orbbec/pyorbbecsdk/blob/68cdfa1/LICENSE)
- [`README.md`](https://github.com/orbbec/pyorbbecsdk/blob/68cdfa1/README.md)
- [`examples/quick_start.py`](https://github.com/orbbec/pyorbbecsdk/blob/68cdfa1/examples/quick_start.py)
- [`src/pyorbbecsdk/frame.cpp`](https://github.com/orbbec/pyorbbecsdk/blob/68cdfa1/src/pyorbbecsdk/frame.cpp)
- [`src/pyorbbecsdk/pipeline.cpp`](https://github.com/orbbec/pyorbbecsdk/blob/68cdfa1/src/pyorbbecsdk/pipeline.cpp)

- 结论：Python 绑定接收 C++ SDK 的帧和采集配置。示例从深度帧取 `get_depth_scale()`，再处理和渲染；显示伪彩不是可直接用于计算的米制深度。
- 验证边界：本次只核对 Python 示例及绑定入口；不将其推断为 C++ SDK 的同步实现或端到端性能。 本次未启动仿真或连接硬件。
