# Ti5HandROS1SDK

> 来源归档（国内具身开源全景）

- **标题：** Ti5HandROS1SDK
- **类型：** repo
- **机构：** 钛虎机器人
- **链接：** https://github.com/ti5robot/Ti5HandROS1SDK
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 钛虎机器人 开源项目 Ti5HandROS1SDK（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-ti5handros1sdk.md`](../../wiki/entities/cn-os-ti5handros1sdk.md)

## 开源状态

- **许可：** 未见固定快照根目录独立许可证，源包 `package.xml` 的 license 值为 TODO。

## 对 wiki 的映射

- [wiki/entities/cn-os-ti5handros1sdk.md](../../wiki/entities/cn-os-ti5handros1sdk.md)

## 一手资料核对

- **固定源码：** [`d56aaeb5`](https://github.com/ti5robot/Ti5HandROS1SDK/tree/d56aaeb5f6cebb6eec125a7c5064a7a1351d12b8)
- **核对范围：** 读取下列固定版本的公开资料；通读状态限本文所述文档与接口，不覆盖固件、SDK 二进制内部或整机联调。未运行上游项目。
- **通读：** 已完成

- [README.md](https://github.com/ti5robot/Ti5HandROS1SDK/blob/d56aaeb5f6cebb6eec125a7c5064a7a1351d12b8/README.md)
- [hand_ws/src/hand_control/package.xml](https://github.com/ti5robot/Ti5HandROS1SDK/blob/d56aaeb5f6cebb6eec125a7c5064a7a1351d12b8/hand_ws/src/hand_control/package.xml)
- [hand_ws/src/hand_control/src/hand_control_node.cpp](https://github.com/ti5robot/Ti5HandROS1SDK/blob/d56aaeb5f6cebb6eec125a7c5064a7a1351d12b8/hand_ws/src/hand_control/src/hand_control_node.cpp)
- [hand_ws/src/hand_control/src/keyboard_publisher.cpp](https://github.com/ti5robot/Ti5HandROS1SDK/blob/d56aaeb5f6cebb6eec125a7c5064a7a1351d12b8/hand_ws/src/hand_control/src/keyboard_publisher.cpp)

**实现证据：** 键盘节点发布整数数组，`hand_control_node` 订阅 `hand_command` 并经串口发出；在当前 `send_command` 中，串口读取被注释且 `read_bytes` 固定为 0，日志不能作为设备应答证据。

**许可：** 未见固定快照根目录独立许可证，源包 `package.xml` 的 license 值为 TODO。

**复现边界：** 未验证设备应答、输入失配或经过现场保护的关节状态读取；此处仅为已公开控制节点的静态阅读。
