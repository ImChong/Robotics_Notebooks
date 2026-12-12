# xensesdk

> 来源归档（国内具身开源全景）

- **标题：** xensesdk
- **类型：** repo
- **机构：** 千觉机器人
- **链接：** https://github.com/XenseRobotics/xensesdk
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 千觉机器人 开源项目 xensesdk（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-xensesdk.md`](../../wiki/entities/cn-os-xensesdk.md)

## 开源状态

- **许可：** 未见固定快照根目录独立许可证；PyPI 安装说明不能单独确定仓库与模型再分发条款。

## 对 wiki 的映射

- [wiki/entities/cn-os-xensesdk.md](../../wiki/entities/cn-os-xensesdk.md)

## 一手资料核对

- **固定源码：** [`d73909c2`](https://github.com/XenseRobotics/xensesdk/tree/d73909c23843f4e2429db21b7f0b362280248835)
- **核对范围：** 读取下列固定版本的公开资料；通读状态限本文所述文档与接口，不覆盖固件、SDK 二进制内部或整机联调。未运行上游项目。
- **通读：** 已完成

- [README.md](https://github.com/XenseRobotics/xensesdk/blob/d73909c23843f4e2429db21b7f0b362280248835/README.md)
- [Examples/example_local_basic.py](https://github.com/XenseRobotics/xensesdk/blob/d73909c23843f4e2429db21b7f0b362280248835/Examples/example_local_basic.py)
- [Examples/example_remote_basic.py](https://github.com/XenseRobotics/xensesdk/blob/d73909c23843f4e2429db21b7f0b362280248835/Examples/example_remote_basic.py)

**实现证据：** 本地基础示例用 `Sensor.create` 并关闭推理，随后以 `selectSensorInfo` 读取原始图、增强差分图及时间戳；远端基础示例以服务识别到的设备地址读取校正图。

**许可：** 未见固定快照根目录独立许可证；PyPI 安装说明不能单独确定仓库与模型再分发条款。

**复现边界：** 仓内公开文档和示例不等于模型权重或推理内部均已核对，估计力场也不是量值溯源报告。
