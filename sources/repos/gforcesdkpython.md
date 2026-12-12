# gForceSDKPython

> 来源归档（国内具身开源全景）

- **标题：** gForceSDKPython
- **类型：** repo
- **机构：** 傲意科技
- **链接：** https://github.com/oymotion/gForceSDKPython
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 傲意科技 开源项目 gForceSDKPython（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-gforcesdkpython.md`](../../wiki/entities/cn-os-gforcesdkpython.md)

## 开源状态

- **许可：** 未见固定快照根目录独立许可证，公开可读不等于允许再分发。

## 对 wiki 的映射

- [wiki/entities/cn-os-gforcesdkpython.md](../../wiki/entities/cn-os-gforcesdkpython.md)

## 一手资料核对

- **固定源码：** [`f20dc45a`](https://github.com/oymotion/gForceSDKPython/tree/f20dc45a7e869588b69497f393a50734c213530c)
- **核对范围：** 读取下列固定版本的公开资料；通读状态限本文所述文档与接口，不覆盖固件、SDK 二进制内部或整机联调。未运行上游项目。
- **通读：** 已完成

- [README.md](https://github.com/oymotion/gForceSDKPython/blob/f20dc45a7e869588b69497f393a50734c213530c/README.md)
- [gforce.py](https://github.com/oymotion/gForceSDKPython/blob/f20dc45a7e869588b69497f393a50734c213530c/gforce.py)

**实现证据：** `GForceProfile` 在连接后订阅命令特征的响应；`startDataNotification` 订阅独立的数据特征并转交事件处理，`stopDataNotification` 可移除通知。

**许可：** 未见固定快照根目录独立许可证，公开可读不等于允许再分发。

**复现边界：** README 声称可用于 Windows 和 Linux，但没有实测覆盖矩阵；不把此接口和使用 bluepy 的旧 ROS 包视为同一实现。
