# xArm-Python-SDK

> 来源归档（国内具身开源全景）

- **标题：** xArm-Python-SDK
- **类型：** repo
- **机构：** 众为创造
- **链接：** https://github.com/xArm-Developer/xArm-Python-SDK
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 众为创造 开源项目 xArm-Python-SDK（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-xarm-python-sdk.md`](../../wiki/entities/cn-os-xarm-python-sdk.md)

## 开源状态

- **许可：** 根目录许可为 UFACTORY BSD 3-Clause 文本；固件不在该许可核查范围。

## 对 wiki 的映射

- [wiki/entities/cn-os-xarm-python-sdk.md](../../wiki/entities/cn-os-xarm-python-sdk.md)

## 一手资料核对

- **固定源码：** [`68279fbd`](https://github.com/xArm-Developer/xArm-Python-SDK/tree/68279fbd6b2cc612f01975981a6c4632a31a6002)
- **核对范围：** 读取下列固定版本的公开资料；通读状态限本文所述文档与接口，不覆盖固件、SDK 二进制内部或整机联调。未运行上游项目。
- **通读：** 已完成

- [README.md](https://github.com/xArm-Developer/xArm-Python-SDK/blob/68279fbd6b2cc612f01975981a6c4632a31a6002/README.md)
- [example/wrapper/common/0002-get_property.py](https://github.com/xArm-Developer/xArm-Python-SDK/blob/68279fbd6b2cc612f01975981a6c4632a31a6002/example/wrapper/common/0002-get_property.py)
- [xarm/wrapper/xarm_api.py](https://github.com/xArm-Developer/xArm-Python-SDK/blob/68279fbd6b2cc612f01975981a6c4632a31a6002/xarm/wrapper/xarm_api.py)
- [LICENSE](https://github.com/xArm-Developer/xArm-Python-SDK/blob/68279fbd6b2cc612f01975981a6c4632a31a6002/LICENSE)

**实现证据：** `XArmAPI` 封装内部机械臂对象；公开属性包括 `connected`、`default_is_radian`、`state`、`error_code` 和位置。示例 `0002-get_property.py` 先启用运动并设模式、状态，再读取属性。

**许可：** 根目录许可为 UFACTORY BSD 3-Clause 文本；固件不在该许可核查范围。

**复现边界：** 固件权限、单位、设备状态与连接成功是不同问题。示例执行 `motion_enable`，不宜直接对运行中的并联设备照搬。
