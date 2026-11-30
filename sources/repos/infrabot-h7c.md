# InfraBot H7C · 官方机械和控制组件

- **类型：** 官方项目仓及源码
- **项目主页：** <https://yaolindong.github.io/infrabot/>
- **代码：** <https://github.com/YaolinDong/infrabot>
- **核对范围：** 核对项目总仓 README、VERSIONS、SAFETY，机械 CAD/BOM 与分项许可证，固件控制循环、SDK 协议、ROS 2 硬件接口；比较固件和 SDK 的 `protocol.h` 内容。
- **通读：** 已完成

| 组件 | 核对提交 | 核对内容 |
|---|---|---|
| [项目总仓](https://github.com/YaolinDong/infrabot) | `5f1f221f5a4265a1c3aee7f068da0439deddce19` | 2026-11-29 北京时间更新的兼容表、文档、许可证清单 |
| [机械 CAD](https://github.com/YaolinDong/infrabot-hardware) | `f526ded7cd6335d752afe084dc3acd09701eda72` | 整臂及 43 个加工件 STEP、BOM；CAD 主要为 CERN-OHL-S-2.0，软件/文档分别看 MIT 和 CC BY 4.0 条款 |
| [固件](https://github.com/YaolinDong/infrabot-firmware) | `4f81eb022d1c6beb4c69c76d234db1461aa8f4f6` | `app/app_tasks.c` 的周期任务、目标接收及监督 |
| [SDK](https://github.com/YaolinDong/infrabot-sdk) | `2e74325f1dc1ef44e6a7ced344ff93c6a95fc16f` | `src/robot.cpp` 的握手、目标发包及遥测，协议头与固件逐字节一致 |
| [ROS 2 驱动](https://github.com/YaolinDong/infrabot-ros2) | `37914f240d409532b1eaa9391ebdb8c47dc151c2` | `infrabot_system.cpp` 的 `write`/`read` 与遥测时效判断 |

项目 README 把 ROS 2 最新发布列为 0.2.0；2026-11-28 兼容表在 H7C 上记录的是固件 0.2.0、SDK 0.2.1、ROS 2 0.1.3、协议 1.1 和描述包 0.1.0。不要把两个表合成一个未经验证的实机版本组合。

在固定固件提交运行上游 `tests/run_host_tests.sh`，通过主机测试（含受控停止与反馈、驱动和 GUI 模拟相关用例）。此验证不含 ARM 交叉构建、刷机、以太网实测或真机运动。

- [官方文档归档](../sites/infrabot-project.md)
- [InfraBot H7C 实体](../../wiki/entities/infrabot-h7c.md)
