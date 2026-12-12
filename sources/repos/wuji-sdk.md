# wuji-sdk

> 来源归档（国内具身开源全景）

- **标题：** wuji-sdk
- **类型：** repo
- **机构：** 舞肌科技
- **链接：** https://github.com/wuji-technology/wuji-sdk
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 舞肌科技 开源项目 wuji-sdk（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-wuji-sdk.md`](../../wiki/entities/cn-os-wuji-sdk.md)

## 开源状态

- **许可：** 根目录 MIT；由此不推断设备固件或第三方模型的再分发条款。

## 对 wiki 的映射

- [wiki/entities/cn-os-wuji-sdk.md](../../wiki/entities/cn-os-wuji-sdk.md)

## 一手资料核对

- **固定源码：** [`9bf6936f`](https://github.com/wuji-technology/wuji-sdk/tree/9bf6936f18f8504954fd260935042170981843da)
- **核对范围：** 读取下列固定版本的公开资料；通读状态限本文所述文档与接口，不覆盖固件、SDK 二进制内部或整机联调。未运行上游项目。
- **通读：** 已完成

- [README.md](https://github.com/wuji-technology/wuji-sdk/blob/9bf6936f18f8504954fd260935042170981843da/README.md)
- [examples/c/wuji_glove/0_connect.c](https://github.com/wuji-technology/wuji-sdk/blob/9bf6936f18f8504954fd260935042170981843da/examples/c/wuji_glove/0_connect.c)
- [examples/c/wuji_glove/1_subscribe_callback.c](https://github.com/wuji-technology/wuji-sdk/blob/9bf6936f18f8504954fd260935042170981843da/examples/c/wuji_glove/1_subscribe_callback.c)
- [LICENSE](https://github.com/wuji-technology/wuji-sdk/blob/9bf6936f18f8504954fd260935042170981843da/LICENSE)

**实现证据：** C 示例先 `wuji_init`，连接示例调用 `wuji_scan_devices`，再建立连接并读取设备信息；手套订阅示例为触觉、关节角、骨架和惯性各注册回调。

**许可：** 根目录 MIT；由此不推断设备固件或第三方模型的再分发条款。

**复现边界：** C 头文件与公开示例不证明全部传输实现、固件或二进制内容已审计，也不能用示例当作频率测量。
