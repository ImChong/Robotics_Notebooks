# flexiv_ros2

> 来源归档（国内具身开源全景）

- **标题：** flexiv_ros2
- **类型：** repo
- **机构：** 非夕科技
- **链接：** https://github.com/flexivrobotics/flexiv_ros2
- **分类：** 工程与工具
- **入库日期：** 2026-09-06
- **一句话说明：** 非夕科技 开源项目 flexiv_ros2（工程与工具），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-flexiv-ros2.md`](../../wiki/entities/cn-os-flexiv-ros2.md)

## 开源状态

- **固定提交的许可范围：** 根目录 Apache-2.0，外部 RDK 按另行说明。

## 对 wiki 的映射

- [wiki/entities/cn-os-flexiv-ros2.md](../../wiki/entities/cn-os-flexiv-ros2.md)

## 一手资料核对

- **固定快照：** [`a165e88a`](https://github.com/flexivrobotics/flexiv_ros2/tree/a165e88a2b41cb7e09b46aa1bfb842718ee783b1)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/flexivrobotics/flexiv_ros2/blob/a165e88a2b41cb7e09b46aa1bfb842718ee783b1/README.md)
- [`flexiv_bringup/launch/flexiv.launch.py`](https://github.com/flexivrobotics/flexiv_ros2/blob/a165e88a2b41cb7e09b46aa1bfb842718ee783b1/flexiv_bringup/launch/flexiv.launch.py)
- [`flexiv_hardware/src/flexiv_hardware_interface.cpp`](https://github.com/flexivrobotics/flexiv_ros2/blob/a165e88a2b41cb7e09b46aa1bfb842718ee783b1/flexiv_hardware/src/flexiv_hardware_interface.cpp)
- [`flexiv_bringup/config/flexiv_controllers.yaml`](https://github.com/flexivrobotics/flexiv_ros2/blob/a165e88a2b41cb7e09b46aa1bfb842718ee783b1/flexiv_bringup/config/flexiv_controllers.yaml)
- [`LICENSE`](https://github.com/flexivrobotics/flexiv_ros2/blob/a165e88a2b41cb7e09b46aa1bfb842718ee783b1/LICENSE)

- **源码要点：** 启动文件生成机器人描述并启动控制器管理器；硬件插件通过 RDK 读取状态，按配置选择关节位置或关节力矩的流式命令。
- **验证边界：** 假硬件可验证节点和接口接线，不验证实机动力学、控制器固件或实时性。
