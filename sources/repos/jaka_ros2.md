# jaka_ros2

> 来源归档（国内具身开源全景）

- **标题：** jaka_ros2
- **类型：** repo
- **机构：** 节卡机器人
- **链接：** https://github.com/JAKARobotics/jaka_ros2
- **分类：** 工程与工具
- **入库日期：** 2026-09-06
- **一句话说明：** 节卡机器人 开源项目 jaka_ros2（工程与工具），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-jaka-ros2.md`](../../wiki/entities/cn-os-jaka-ros2.md)

## 开源状态

- **固定提交的许可范围：** 固定快照无根许可；驱动包清单还是 TODO，不假定公开源码可以再分发。

## 对 wiki 的映射

- [wiki/entities/cn-os-jaka-ros2.md](../../wiki/entities/cn-os-jaka-ros2.md)

## 一手资料核对

- **固定快照：** [`f6b28c6b`](https://github.com/JAKARobotics/jaka_ros2/tree/f6b28c6be93f289f101c6cc3907caf7804fb1a47)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/JAKARobotics/jaka_ros2/blob/f6b28c6be93f289f101c6cc3907caf7804fb1a47/README.md)
- [`src/jaka_driver/launch/robot_start.launch.py`](https://github.com/JAKARobotics/jaka_ros2/blob/f6b28c6be93f289f101c6cc3907caf7804fb1a47/src/jaka_driver/launch/robot_start.launch.py)
- [`src/jaka_driver/src/jaka_driver.cpp`](https://github.com/JAKARobotics/jaka_ros2/blob/f6b28c6be93f289f101c6cc3907caf7804fb1a47/src/jaka_driver/src/jaka_driver.cpp)
- [`src/jaka_planner/src/moveit_server.cpp`](https://github.com/JAKARobotics/jaka_ros2/blob/f6b28c6be93f289f101c6cc3907caf7804fb1a47/src/jaka_planner/src/moveit_server.cpp)
- [`src/jaka_driver/package.xml`](https://github.com/JAKARobotics/jaka_ros2/blob/f6b28c6be93f289f101c6cc3907caf7804fb1a47/src/jaka_driver/package.xml)

- **源码要点：** robot_start 启动驱动节点；驱动注册关节、直线和运动学服务并把请求转交厂商 SDK。
- **验证边界：** 预编译 libjakaAPI.so 内部未审计；配置默认行为不是跨发行版兼容性或实时保证。
