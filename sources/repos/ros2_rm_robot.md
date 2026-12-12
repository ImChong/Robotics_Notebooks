# ros2_rm_robot

> 来源归档（国内具身开源全景）

- **标题：** ros2_rm_robot
- **类型：** repo
- **机构：** 睿尔曼智能
- **链接：** https://github.com/RealManRobot/ros2_rm_robot
- **分类：** 工程与工具
- **入库日期：** 2026-09-06
- **一句话说明：** 睿尔曼智能 开源项目 ros2_rm_robot（工程与工具），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-ros2-rm-robot.md`](../../wiki/entities/cn-os-ros2-rm-robot.md)

## 开源状态

- **许可：** 根目录 Apache-2.0；固件、硬件与依赖的条款独立。

## 对 wiki 的映射

- [wiki/entities/cn-os-ros2-rm-robot.md](../../wiki/entities/cn-os-ros2-rm-robot.md)

## 一手资料核对

- **固定源码：** [`5f6c295d`](https://github.com/RealManRobot/ros2_rm_robot/tree/5f6c295d4f181c8428302e211e9cb53a4c3983bf)
- **核对范围：** 读取下列固定版本的公开资料；通读状态限本文所述文档与接口，不覆盖固件、SDK 二进制内部或整机联调。未运行上游项目。
- **通读：** 已完成

- [README.md](https://github.com/RealManRobot/ros2_rm_robot/blob/5f6c295d4f181c8428302e211e9cb53a4c3983bf/README.md)
- [rm_bringup/README.md](https://github.com/RealManRobot/ros2_rm_robot/blob/5f6c295d4f181c8428302e211e9cb53a4c3983bf/rm_bringup/README.md)
- [rm_arm_examples/get_arm_state/src/api_Get_Arm_State_demo.cpp](https://github.com/RealManRobot/ros2_rm_robot/blob/5f6c295d4f181c8428302e211e9cb53a4c3983bf/rm_arm_examples/get_arm_state/src/api_Get_Arm_State_demo.cpp)
- [LICENSE](https://github.com/RealManRobot/ros2_rm_robot/blob/5f6c295d4f181c8428302e211e9cb53a4c3983bf/LICENSE)

**实现证据：** `GetArmState` 示例向驱动请求关节状态、软件版本和力信息，并订阅各自结果；README 的统一入口分别列出仿真和真实机械臂配置，并说明 6fb/6f 的命名兼容。

**许可：** 根目录 Apache-2.0；固件、硬件与依赖的条款独立。

**复现边界：** 不据读到六维力消息推断每个机型都具有同样传感器，也未验证实机动作。
