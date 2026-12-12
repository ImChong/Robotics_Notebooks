# ros2_sdk

> 来源归档（国内具身开源全景）

- **标题：** ros2_sdk
- **类型：** repo
- **机构：** 星动纪元
- **链接：** https://github.com/roboterax/ros2_sdk
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 星动纪元 开源项目 ros2_sdk（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-ros2-sdk.md`](../../wiki/entities/cn-os-ros2-sdk.md)

## 开源状态

- **许可：** 根目录 Apache-2.0，关联硬件、依赖和闭源组件另核。

## 对 wiki 的映射

- [wiki/entities/cn-os-ros2-sdk.md](../../wiki/entities/cn-os-ros2-sdk.md)

## 一手资料核对

- **固定源码：** [`0035f236`](https://github.com/linker-bot/linkerhand-ros2-sdk/tree/0035f236c98b644aba6d9e972359df3fa1af4342)
- **核对范围：** 读取下列固定版本的公开资料；通读状态限本文所述文档与接口，不覆盖固件、SDK 二进制内部或整机联调。未运行上游项目。
- **通读：** 已完成

- [README.md](https://github.com/linker-bot/linkerhand-ros2-sdk/blob/0035f236c98b644aba6d9e972359df3fa1af4342/README.md)
- [linker_hand_ros2_sdk/launch/linker_hand.launch.py](https://github.com/linker-bot/linkerhand-ros2-sdk/blob/0035f236c98b644aba6d9e972359df3fa1af4342/linker_hand_ros2_sdk/launch/linker_hand.launch.py)
- [examples/setting_info/setting_info/setting_info_node.py](https://github.com/linker-bot/linkerhand-ros2-sdk/blob/0035f236c98b644aba6d9e972359df3fa1af4342/examples/setting_info/setting_info/setting_info_node.py)
- [LICENSE](https://github.com/linker-bot/linkerhand-ros2-sdk/blob/0035f236c98b644aba6d9e972359df3fa1af4342/LICENSE)

**实现证据：** 单手 launch 通过 Node 启动 `linker_hand_sdk`，传入手侧、手型、压力开关及 CAN 或 Modbus 配置；双手 README 给另一启动入口。

**许可：** 根目录 Apache-2.0，关联硬件、依赖和闭源组件另核。

**复现边界：** 支持型号随快照变化；配置允许启用压力读数并不证明实际传感器已安装或校准。
