# mycobot_ros

> 来源归档（国内具身开源全景）

- **标题：** mycobot_ros
- **类型：** repo
- **机构：** 大象机器人
- **链接：** https://github.com/elephantrobotics/mycobot_ros
- **分类：** 仿真环境
- **入库日期：** 2026-09-06
- **一句话说明：** 大象机器人 开源项目 mycobot_ros（仿真环境），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-mycobot-ros.md`](../../wiki/entities/cn-os-mycobot-ros.md)

## 开源状态

- **固定提交的许可范围：** 根许可证正文为 BSD 3-Clause，署名栏仍为占位文本，组件条款另查。

## 对 wiki 的映射

- [wiki/entities/cn-os-mycobot-ros.md](../../wiki/entities/cn-os-mycobot-ros.md)

## 一手资料核对

- **固定快照：** [`c0d6fbe8`](https://github.com/elephantrobotics/mycobot_ros/tree/c0d6fbe8f7d9b18b46a9fcb0b041e5bc2d66196b)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/elephantrobotics/mycobot_ros/blob/c0d6fbe8f7d9b18b46a9fcb0b041e5bc2d66196b/README.md)
- [`mycobot_280/mycobot_280/launch/slider_control.launch`](https://github.com/elephantrobotics/mycobot_ros/blob/c0d6fbe8f7d9b18b46a9fcb0b041e5bc2d66196b/mycobot_280/mycobot_280/launch/slider_control.launch)
- [`mycobot_280/mycobot_280/scripts/slider_control.py`](https://github.com/elephantrobotics/mycobot_ros/blob/c0d6fbe8f7d9b18b46a9fcb0b041e5bc2d66196b/mycobot_280/mycobot_280/scripts/slider_control.py)
- [`mycobot_280/mycobot_280/package.xml`](https://github.com/elephantrobotics/mycobot_ros/blob/c0d6fbe8f7d9b18b46a9fcb0b041e5bc2d66196b/mycobot_280/mycobot_280/package.xml)
- [`LICENSE`](https://github.com/elephantrobotics/mycobot_ros/blob/c0d6fbe8f7d9b18b46a9fcb0b041e5bc2d66196b/LICENSE)

- **源码要点：** ROS launch 拉起描述和可视化节点，脚本订阅 JointState，将弧度转角度并通过 MyCobot280 发送。与 ROS 2 版不同，该脚本构造 SDK 对象使用读取的 baud 参数。
- **验证边界：** 仅核对 280 的一条 ROS 1 示例，不能类推所有包、MoveIt 执行或实机精度。
