# xarm_ros2

> 来源归档（国内具身开源全景）

- **标题：** xarm_ros2
- **类型：** repo
- **机构：** 众为创造
- **链接：** https://github.com/xArm-Developer/xarm_ros2
- **分类：** 仿真环境
- **入库日期：** 2026-09-06
- **一句话说明：** 众为创造 开源项目 xarm_ros2（仿真环境），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-xarm-ros2.md`](../../wiki/entities/cn-os-xarm-ros2.md)

## 开源状态

- **许可：** 根目录为 UFACTORY BSD 3-Clause 文本，第三方插件与子模块条款另查。

## 对 wiki 的映射

- [wiki/entities/cn-os-xarm-ros2.md](../../wiki/entities/cn-os-xarm-ros2.md)

## 一手资料核对

- **固定源码：** [`34f6b766`](https://github.com/xArm-Developer/xarm_ros2/tree/34f6b7667a47d8b2b934411701e85e76b6dab239)
- **核对范围：** 读取下列固定版本的公开资料；通读状态限本文所述文档与接口，不覆盖固件、SDK 二进制内部或整机联调。未运行上游项目。
- **通读：** 已完成

- [ReadMe.md](https://github.com/xArm-Developer/xarm_ros2/blob/34f6b7667a47d8b2b934411701e85e76b6dab239/ReadMe.md)
- [.gitmodules](https://github.com/xArm-Developer/xarm_ros2/blob/34f6b7667a47d8b2b934411701e85e76b6dab239/.gitmodules)
- [demo/mbot_demo/launch/mbot_moveit_fake.launch.py](https://github.com/xArm-Developer/xarm_ros2/blob/34f6b7667a47d8b2b934411701e85e76b6dab239/demo/mbot_demo/launch/mbot_moveit_fake.launch.py)
- [demo/mbot_demo/launch/mbot_moveit_realmove.launch.py](https://github.com/xArm-Developer/xarm_ros2/blob/34f6b7667a47d8b2b934411701e85e76b6dab239/demo/mbot_demo/launch/mbot_moveit_realmove.launch.py)
- [LICENSE](https://github.com/xArm-Developer/xarm_ros2/blob/34f6b7667a47d8b2b934411701e85e76b6dab239/LICENSE)

**实现证据：** 移动底座示例的 fake launch 使用 `UFRobotFakeSystemHardware`，realmove 使用 `UFRobotSystemHardware`；两者都会装载模型与 MoveIt、ros2_control。仓含 SDK 子模块。

**许可：** 根目录为 UFACTORY BSD 3-Clause 文本，第三方插件与子模块条款另查。

**复现边界：** 不同 ROS 发行版的配置不保证互换；插件选对也不代表实际运动或现场保护已验证。
