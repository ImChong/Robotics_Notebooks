# engineai_ros2_workspace

> 来源归档（国内具身开源全景）

- **标题：** engineai_ros2_workspace
- **类型：** repo
- **机构：** 众擎机器人
- **链接：** https://github.com/engineai-robotics/engineai_ros2_workspace
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 众擎机器人 开源项目 engineai_ros2_workspace（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-engineai-ros2-workspace.md`](../../wiki/entities/cn-os-engineai-ros2-workspace.md)

## 开源状态

- **许可：** 根目录 BSD 3-Clause；外部仿真器、模型和固件另核。

## 对 wiki 的映射

- [wiki/entities/cn-os-engineai-ros2-workspace.md](../../wiki/entities/cn-os-engineai-ros2-workspace.md)

## 一手资料核对

- **固定源码：** [`42c0f122`](https://github.com/engineai-robotics/engineai_ros2_workspace/tree/42c0f1227058adb55b0455bd1b724e5428c91448)
- **核对范围：** 读取下列固定版本的公开资料；通读状态限本文所述文档与接口，不覆盖固件、SDK 二进制内部或整机联调。未运行上游项目。
- **通读：** 已完成

- [README.md](https://github.com/engineai-robotics/engineai_ros2_workspace/blob/42c0f1227058adb55b0455bd1b724e5428c91448/README.md)
- [src/interface_example/scripts/joint_bridge_example.py](https://github.com/engineai-robotics/engineai_ros2_workspace/blob/42c0f1227058adb55b0455bd1b724e5428c91448/src/interface_example/scripts/joint_bridge_example.py)
- [src/interface_example/launch/rl_basic_example.launch.py](https://github.com/engineai-robotics/engineai_ros2_workspace/blob/42c0f1227058adb55b0455bd1b724e5428c91448/src/interface_example/launch/rl_basic_example.launch.py)
- [LICENSE](https://github.com/engineai-robotics/engineai_ros2_workspace/blob/42c0f1227058adb55b0455bd1b724e5428c91448/LICENSE)

**实现证据：** Python 关节桥示例读取关节与运动状态，等待首帧后建立轨迹和定时器；运行时检查 joint bridge 状态并向对应接收方发布关节消息。RL launch 是单独入口。

**许可：** 根目录 BSD 3-Clause；外部仿真器、模型和固件另核。

**复现边界：** 固定 README 说明模拟器当前仅支持 joint bridge；不据此宣称完整运动控制器已发布或可直接用模拟验证所有实机模式。
