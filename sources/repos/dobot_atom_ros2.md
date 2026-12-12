# dobot_atom_ros2

> 来源归档（国内具身开源全景）

- **标题：** dobot_atom_ros2
- **类型：** repo
- **机构：** 越疆科技
- **链接：** https://github.com/Dobot-Arm/dobot_atom_ros2
- **分类：** 工程与工具
- **入库日期：** 2026-09-06
- **一句话说明：** 越疆科技 开源项目 dobot_atom_ros2（工程与工具），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-dobot-atom-ros2.md`](../../wiki/entities/cn-os-dobot-atom-ros2.md)

## 开源状态

- **许可：** 未见固定快照根目录独立许可证；公开源码与接口文档不自动授予再分发条款。

## 对 wiki 的映射

- [wiki/entities/cn-os-dobot-atom-ros2.md](../../wiki/entities/cn-os-dobot-atom-ros2.md)

## 一手资料核对

- **固定源码：** [`695c8da4`](https://github.com/Dobot-Arm/dobot_atom_ros2/tree/695c8da4bca8da43b4e2171480f3e63cc9239c0e)
- **核对范围：** 读取下列固定版本的公开资料；通读状态限本文所述文档与接口，不覆盖固件、SDK 二进制内部或整机联调。未运行上游项目。
- **通读：** 已完成

- [README.md](https://github.com/Dobot-Arm/dobot_atom_ros2/blob/695c8da4bca8da43b4e2171480f3e63cc9239c0e/README.md)
- [README/DDS Interface-EN.md](https://github.com/Dobot-Arm/dobot_atom_ros2/blob/695c8da4bca8da43b4e2171480f3e63cc9239c0e/README/DDS%20Interface-EN.md)
- [atom_control_examples/src/hands_state_reader.cpp](https://github.com/Dobot-Arm/dobot_atom_ros2/blob/695c8da4bca8da43b4e2171480f3e63cc9239c0e/atom_control_examples/src/hands_state_reader.cpp)

**实现证据：** 源码中的 `HandsStateReader` 订阅 ROS 2 `/hands/state` 并输出两侧手的状态字段；DDS 接口文档另给 `rt/hands/state` 约 125 Hz 的典型发布频率，不能拿它当本读取器的实测频率。

**许可：** 未见固定快照根目录独立许可证；公开源码与接口文档不自动授予再分发条款。

**复现边界：** 仿真依赖、控制器和真实力矩性能均未实测；接口文档中的周期不是现场时延保证。
