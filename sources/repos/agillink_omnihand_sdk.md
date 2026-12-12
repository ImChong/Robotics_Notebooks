# agillink_omnihand_sdk

> 来源归档（国内具身开源全景）

- **标题：** agillink_omnihand_sdk
- **类型：** repo
- **机构：** 智元机器人
- **链接：** https://github.com/AgibotTech/agillink_omnihand_sdk
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 智元机器人 开源项目 agillink_omnihand_sdk（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-agillink-omnihand-sdk.md`](../../wiki/entities/cn-os-agillink-omnihand-sdk.md)

## 开源状态

- **许可：** README 声明 Mulan PSL v2；固定快照未见单独根目录许可证文件，不能推断第三方预编译库承接相同条款。

## 对 wiki 的映射

- [wiki/entities/cn-os-agillink-omnihand-sdk.md](../../wiki/entities/cn-os-agillink-omnihand-sdk.md)

## 一手资料核对

- **固定源码：** [`e64fb0ea`](https://github.com/AgibotTech/agillink_omnihand_sdk/tree/e64fb0ea4dd159caa51f9fc4c360339972c93d22)
- **核对范围：** 读取下列固定版本的公开资料；通读状态限本文所述文档与接口，不覆盖固件、SDK 二进制内部或整机联调。未运行上游项目。
- **通读：** 已完成

- [README.md](https://github.com/AgibotTech/agillink_omnihand_sdk/blob/e64fb0ea4dd159caa51f9fc4c360339972c93d22/README.md)
- [linux/x64/python/demo/omnihand_3_lite/demo_canfd_serial.py](https://github.com/AgibotTech/agillink_omnihand_sdk/blob/e64fb0ea4dd159caa51f9fc4c360339972c93d22/linux/x64/python/demo/omnihand_3_lite/demo_canfd_serial.py)

**实现证据：** Linux x64 的 OmniHand 3 Lite Python 示例按所选后端调用 PCAN、HCAN、SocketCAN 或 ZLGCAN 构造接口，随后读取厂商信息和关节位置。API 文档另列不依赖实机连接的运动学计算。

**许可：** README 声明 Mulan PSL v2；固定快照未见单独根目录许可证文件，不能推断第三方预编译库承接相同条款。

**复现边界：** 示例包含执行手势动作，不是纯只读探测；已发布驱动绑定不意味所有二进制内部与固件均可审计。
