# LogosIntelligenceLab/Sim2real-Workbench

- **URL：** <https://github.com/LogosIntelligenceLab/Sim2real-Workbench>（44221e2ede06255246b5dd7755266fe92d9070e1）
- **核对范围：** README 全文、docs/architecture.md 的模块/接口/参考合成、docs/checkpoints.md 全文、G1 recorder/export YAML、`src/motion/reference/src/node.cpp` 发布器、`src/control/wbc/src/node.cpp` 订阅/动作发布、`src/data/recorder/src/main.cpp`、`src/data/dataset_tools/python/robot_dataset_tools/lerobot_convert.py` 时间戳检查及转换入口；未编译 ROS 或连接设备。
- **通读：** 已完成

Workbench 为 C++控制/ROS消息与 Web 工作台，Reference 发布唯一路由 /robot/reference；WBC 订阅参考并发布 /robot/action、/robot/state；episode_recorder 保存 MCAP，转换器按时间戳选样，默认 compact_v1 30Hz、max_age_s0.2，动作来自参考 joints/root/hand而不是低层 action 或操作者原姿。缺失腕部相机标记、独立的采样时间记录；训练下游仍需自己的数据通路检查。默认 GMR + MimicLite v1.1，显式切换 Humaniom-WBC；所有五个 G1 profile 还需 Velocity。仓库包含 profiles，不打包所需权重；SMR、MotionPlanner、WBC 独立下载。当前 HEAD 的 Sim2real Workbench 与 OpenHumaniom 仓库内固定 LogosDeploy v1.3 不应无检查互换。源码 Apache-2.0（LICENSE），第三方权重遵循各自许可。

[技术博客](../sites/humaniom-wbc.md) · [对应实体](../../wiki/entities/humaniom-wbc.md)。
