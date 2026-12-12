# frcobot_ros2

> 来源归档（国内具身开源全景）

- **标题：** frcobot_ros2
- **类型：** repo
- **机构：** 法奥意威
- **链接：** https://github.com/FAIR-INNOVATION/frcobot_ros2
- **分类：** 工程与工具
- **入库日期：** 2026-09-06
- **一句话说明：** 法奥意威 开源项目 frcobot_ros2（工程与工具），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-frcobot-ros2.md`](../../wiki/entities/cn-os-frcobot-ros2.md)

## 开源状态

- **固定提交的许可范围：** 固定快照无根许可；所核对硬件包清单还是 TODO，不假定公开源码可以再分发。

## 对 wiki 的映射

- [wiki/entities/cn-os-frcobot-ros2.md](../../wiki/entities/cn-os-frcobot-ros2.md)

## 一手资料核对

- **固定快照：** [`eb6d7ce4`](https://github.com/FAIR-INNOVATION/frcobot_ros2/tree/eb6d7ce40071aeb1a0c06e40e95f3be46bd7594e)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/FAIR-INNOVATION/frcobot_ros2/blob/eb6d7ce40071aeb1a0c06e40e95f3be46bd7594e/README.md)
- [`fairino_msgs/srv/RemoteCmdInterface.srv`](https://github.com/FAIR-INNOVATION/frcobot_ros2/blob/eb6d7ce40071aeb1a0c06e40e95f3be46bd7594e/fairino_msgs/srv/RemoteCmdInterface.srv)
- [`fairino_hardware_v4_0_1/src/command_server_node.cpp`](https://github.com/FAIR-INNOVATION/frcobot_ros2/blob/eb6d7ce40071aeb1a0c06e40e95f3be46bd7594e/fairino_hardware_v4_0_1/src/command_server_node.cpp)
- [`fairino_hardware_v4_0_1/src/fairino_hardware_interface.cpp`](https://github.com/FAIR-INNOVATION/frcobot_ros2/blob/eb6d7ce40071aeb1a0c06e40e95f3be46bd7594e/fairino_hardware_v4_0_1/src/fairino_hardware_interface.cpp)
- [`fairino_hardware_v4_0_1/src/command_server.cpp`](https://github.com/FAIR-INNOVATION/frcobot_ros2/blob/eb6d7ce40071aeb1a0c06e40e95f3be46bd7594e/fairino_hardware_v4_0_1/src/command_server.cpp)
- [`fairino_hardware_v4_0_1/src/CNDE_thread.cpp`](https://github.com/FAIR-INNOVATION/frcobot_ros2/blob/eb6d7ce40071aeb1a0c06e40e95f3be46bd7594e/fairino_hardware_v4_0_1/src/CNDE_thread.cpp)
- [`fairino10_v6_moveit2_config/config/fairino10_v6_robot.ros2_control.xacro`](https://github.com/FAIR-INNOVATION/frcobot_ros2/blob/eb6d7ce40071aeb1a0c06e40e95f3be46bd7594e/fairino10_v6_moveit2_config/config/fairino10_v6_robot.ros2_control.xacro)
- [`fairino_hardware_v4_0_1/package.xml`](https://github.com/FAIR-INNOVATION/frcobot_ros2/blob/eb6d7ce40071aeb1a0c06e40e95f3be46bd7594e/fairino_hardware_v4_0_1/package.xml)

- **源码要点：** 服务定义把命令串和返回串分开；具体命令由服务节点解析。硬件插件路径由控制器管理器另行调用，会读写机器人接口。 固定的 fairino10_v6 模型文件默认配置 mock_components/GenericSystem；这是模拟硬件接口，接实机需另用对应的硬件插件及其配置。
- **验证边界：** 多版本目录不能互换；预编译厂商库、正式控制器端实现和实机时延未审核。
