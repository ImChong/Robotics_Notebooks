# xense-ros

> 来源归档（国内具身开源全景）

- **标题：** xense-ros
- **类型：** repo
- **机构：** 千觉机器人
- **链接：** https://github.com/XenseRobotics/xense-ros
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 千觉机器人 开源项目 xense-ros（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-xense-ros.md`](../../wiki/entities/cn-os-xense-ros.md)

## 开源状态

- **许可：** 未见固定快照根目录独立许可证；ROS 2 包 `package.xml` 声明 MIT，不据此替独立 SDK 下结论。

## 对 wiki 的映射

- [wiki/entities/cn-os-xense-ros.md](../../wiki/entities/cn-os-xense-ros.md)

## 一手资料核对

- **固定源码：** [`c8395f5b`](https://github.com/XenseRobotics/xense-ros/tree/c8395f5bc279575e6a19e36181d09d5b6e3804cf)
- **核对范围：** 读取下列固定版本的公开资料；通读状态限本文所述文档与接口，不覆盖固件、SDK 二进制内部或整机联调。未运行上游项目。
- **通读：** 已完成

- [README.md](https://github.com/XenseRobotics/xense-ros/blob/c8395f5bc279575e6a19e36181d09d5b6e3804cf/README.md)
- [src/xense_ros2/xense_ros2/xense_publisher_ros2.py](https://github.com/XenseRobotics/xense-ros/blob/c8395f5bc279575e6a19e36181d09d5b6e3804cf/src/xense_ros2/xense_ros2/xense_publisher_ros2.py)
- [src/xense_ros2/launch/xense_publisher_launch.py](https://github.com/XenseRobotics/xense-ros/blob/c8395f5bc279575e6a19e36181d09d5b6e3804cf/src/xense_ros2/launch/xense_publisher_launch.py)
- [src/xense_ros2/package.xml](https://github.com/XenseRobotics/xense-ros/blob/c8395f5bc279575e6a19e36181d09d5b6e3804cf/src/xense_ros2/package.xml)

**实现证据：** ROS 2 的 `XensePublisher` 由 launch 启动，定时读取 SDK 结果并发布力阵列、合力、整流图、深度、标记点及状态；某些输出须成功读取后才发布。

**许可：** 未见固定快照根目录独立许可证；ROS 2 包 `package.xml` 声明 MIT，不据此替独立 SDK 下结论。

**复现边界：** ROS 封装无法补足设备或 SDK 本身的模型、驱动和同步边界；错误状态不代表一定持续输出其他通道。
