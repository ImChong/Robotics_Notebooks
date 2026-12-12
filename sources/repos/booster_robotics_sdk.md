# booster_robotics_sdk

> 来源归档（国内具身开源全景）

- **标题：** booster_robotics_sdk
- **类型：** repo
- **机构：** 加速进化
- **链接：** https://github.com/BoosterRobotics/booster_robotics_sdk
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 加速进化 开源项目 booster_robotics_sdk（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-booster-robotics-sdk.md`](../../wiki/entities/cn-os-booster-robotics-sdk.md)

## 开源状态

- **固定提交的许可范围：** 根目录 Apache-2.0 声明；预编译库未审计。

## 对 wiki 的映射

- [wiki/entities/cn-os-booster-robotics-sdk.md](../../wiki/entities/cn-os-booster-robotics-sdk.md)

## 一手资料核对

- **固定快照：** [`87a9a26d`](https://github.com/BoosterRobotics/booster_robotics_sdk/tree/87a9a26d06a94ddd50968e7576f1170f6fa5a80f)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/BoosterRobotics/booster_robotics_sdk/blob/87a9a26d06a94ddd50968e7576f1170f6fa5a80f/README.md)
- [`example/high_level/b1_loco_example_client.cpp`](https://github.com/BoosterRobotics/booster_robotics_sdk/blob/87a9a26d06a94ddd50968e7576f1170f6fa5a80f/example/high_level/b1_loco_example_client.cpp)
- [`include/booster/robot/b1/b1_loco_client.hpp`](https://github.com/BoosterRobotics/booster_robotics_sdk/blob/87a9a26d06a94ddd50968e7576f1170f6fa5a80f/include/booster/robot/b1/b1_loco_client.hpp)
- [`example/low_level/low_level_subscriber.cpp`](https://github.com/BoosterRobotics/booster_robotics_sdk/blob/87a9a26d06a94ddd50968e7576f1170f6fa5a80f/example/low_level/low_level_subscriber.cpp)
- [`example/low_level/low_level_publisher.cpp`](https://github.com/BoosterRobotics/booster_robotics_sdk/blob/87a9a26d06a94ddd50968e7576f1170f6fa5a80f/example/low_level/low_level_publisher.cpp)
- [`LICENSE`](https://github.com/BoosterRobotics/booster_robotics_sdk/blob/87a9a26d06a94ddd50968e7576f1170f6fa5a80f/LICENSE)

- **源码要点：** 高层示例经 B1LocoClient 将请求交给 SDK，低层消息收发不走相同调用契约。 高层示例的首个参数是网络接口名，供 ChannelFactory 初始化；不是机器人 IP。B1LocoClient 的返回码不代表外部测量已确认机器人到达目标。
- **验证边界：** 预编译 SDK 库和机器人控制器不在本次源码核对范围；不据示例推断固件实现或时延。
