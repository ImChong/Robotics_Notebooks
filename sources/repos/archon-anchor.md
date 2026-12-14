# Archon Robotics Anchor 1 部署仓库

- **链接：** https://github.com/ArchonRobotics/anchor
- **核对版本：** [5da568b7eff66ebef428f9536dcaf9ccbe8e1760](https://github.com/ArchonRobotics/anchor/tree/5da568b7eff66ebef428f9536dcaf9ccbe8e1760)
- **发布：** 官方 README 记载 2026-12-14 发布部署源码和模型权重；主仓 Apache-2.0，第三方依赖保留各自许可证。
- **配套：** [文档](https://archonrobotics.github.io/anchor/) · [发布权重入口](https://huggingface.co/ArchonRobotics/anchor)。
- **通读：** 已完成
- **核对范围：** 发布 README、模型 I/O、离线 MuJoCo 入口及 C++ 控制周期和独立命令发布线程。未安装、下载权重、运行仿真或连接实机；部署发布不等于论文完整训练栈与训练数据开放。

公开包 `anchor_1_release_v0` 采用 50 Hz 策略更新、64 维运动 token、29 维动作。可从 MuJoCo 仿真离线回放入口开始，再比较参考目标反馈和重建目标反馈。PN-Link 与 PICO 为另外的输入路径。
