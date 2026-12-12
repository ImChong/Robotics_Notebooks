# gForceSDKEmbedded

> 来源归档（国内具身开源全景）

- **标题：** gForceSDKEmbedded
- **类型：** repo
- **机构：** 傲意科技
- **链接：** https://github.com/oymotion/gForceSDKEmbedded
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 傲意科技 开源项目 gForceSDKEmbedded（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-gforcesdkembedded.md`](../../wiki/entities/cn-os-gforcesdkembedded.md)

## 开源状态

- **许可：** 未见固定快照根目录独立许可证；头文件有 OYMotion 版权声明，不能据此推断再分发权利。

## 对 wiki 的映射

- [wiki/entities/cn-os-gforcesdkembedded.md](../../wiki/entities/cn-os-gforcesdkembedded.md)

## 一手资料核对

- **固定源码：** [`74aeeda4`](https://github.com/oymotion/gForceSDKEmbedded/tree/74aeeda48039a029e0002ecf855f3a25198b359b)
- **核对范围：** 读取下列固定版本的公开资料；通读状态限本文所述文档与接口，不覆盖固件、SDK 二进制内部或整机联调。未运行上游项目。
- **通读：** 已完成

- [README.md](https://github.com/oymotion/gForceSDKEmbedded/blob/74aeeda48039a029e0002ecf855f3a25198b359b/README.md)
- [gForceAdapterC.h](https://github.com/oymotion/gForceSDKEmbedded/blob/74aeeda48039a029e0002ecf855f3a25198b359b/gForceAdapterC.h)
- [gForceDataTypes.h](https://github.com/oymotion/gForceSDKEmbedded/blob/74aeeda48039a029e0002ecf855f3a25198b359b/gForceDataTypes.h)
- [gForceAdapterC.c](https://github.com/oymotion/gForceSDKEmbedded/blob/74aeeda48039a029e0002ecf855f3a25198b359b/gForceAdapterC.c)

**实现证据：** `gForceJoint` 将腕带 BLE 数据转发给 AVR 或 ARM UART；`GF_Init` 注册读字节与毫秒计时回调，`GF_GetGForceData` 从回调取数并解析为 `GF_Data`，另有四元数转换 API。

**许可：** 未见固定快照根目录独立许可证；头文件有 OYMotion 版权声明，不能据此推断再分发权利。

**复现边界：** 源码只覆盖主机上的适配器，不证明腕带固件公开或不同传感器版本的包格式兼容。
