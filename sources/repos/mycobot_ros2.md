# mycobot_ros2

> 来源归档（国内具身开源全景）

- **标题：** mycobot_ros2
- **类型：** repo
- **机构：** 大象机器人
- **链接：** https://github.com/elephantrobotics/mycobot_ros2
- **分类：** 仿真环境
- **入库日期：** 2026-09-06
- **一句话说明：** 大象机器人 开源项目 mycobot_ros2（仿真环境），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-mycobot-ros2.md`](../../wiki/entities/cn-os-mycobot-ros2.md)

## 开源状态

- **固定提交的许可范围：** 所核对的 280 子包有 BSD 2-Clause；不能推及所有其他包和配套固件。

## 对 wiki 的映射

- [wiki/entities/cn-os-mycobot-ros2.md](../../wiki/entities/cn-os-mycobot-ros2.md)

## 一手资料核对

- **固定快照：** [`d42ff61a`](https://github.com/elephantrobotics/mycobot_ros2/tree/d42ff61a78122c79246623391540d75738b03b23)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/elephantrobotics/mycobot_ros2/blob/d42ff61a78122c79246623391540d75738b03b23/README.md)
- [`mycobot_280/mycobot_280/launch/slider_control.launch.py`](https://github.com/elephantrobotics/mycobot_ros2/blob/d42ff61a78122c79246623391540d75738b03b23/mycobot_280/mycobot_280/launch/slider_control.launch.py)
- [`mycobot_280/mycobot_280/mycobot_280/slider_control.py`](https://github.com/elephantrobotics/mycobot_ros2/blob/d42ff61a78122c79246623391540d75738b03b23/mycobot_280/mycobot_280/mycobot_280/slider_control.py)
- [`mycobot_280/mycobot_280/setup.py`](https://github.com/elephantrobotics/mycobot_ros2/blob/d42ff61a78122c79246623391540d75738b03b23/mycobot_280/mycobot_280/setup.py)
- [`mycobot_280/mycobot_280/LICENSE`](https://github.com/elephantrobotics/mycobot_ros2/blob/d42ff61a78122c79246623391540d75738b03b23/mycobot_280/mycobot_280/LICENSE)

- **源码要点：** 启动文件拉起 JointState GUI、robot_state_publisher、RViz 和滑块节点；滑块回调将弧度转为角度传给 MyCobot280。
- **验证边界：** 此路线不是 MoveIt 执行或闭环测试；不能把其他本体、串口适配或消息单位照搬到 280。
