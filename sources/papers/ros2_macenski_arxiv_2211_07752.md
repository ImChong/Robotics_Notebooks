# Robot Operating System 2: Design, Architecture, and Uses In The Wild

- **类型：** Review（Science Robotics，2022）
- **作者：** Steve Macenski、Tully Foote、Brian Gerkey、Chris Lalancette、William Woodall
- **机构：** Samsung Research America、Open Robotics
- **论文：** <https://arxiv.org/abs/2211.07752>（v1，作者接受稿，2022-11-14）
- **正式期刊：** <https://doi.org/10.1126/scirobotics.abm6074>
- **官方代码：** <https://github.com/ros2/rclcpp>、<https://github.com/ros2/examples>
- **文档：** <https://docs.ros.org/en/humble/index.html>
- **通读：** 已完成
- **核对范围：** arXiv v1 PDF 全文 §I–VI、Table I、Fig. 1–5、引用 [1–47]；正式期刊排版版本未另取。核对 Humble examples 的 `rclcpp/topics/minimal_publisher/member_function.cpp`（blob b211a5eb78be004f8b4cdbd7caf18782962cccba），未运行 ROS2 进程或复做网络试验。
- **核对日期：** 2026-12-25
- **软件许可：** 论文述 ROS2 核心 Apache-2.0；各包单独核对许可。

## 关键审计

- RCLCPP/RCLPY → RCL → RMW → DDS；同进程 intra-process 可绕过序列化和网络传输，组合节点与执行器可在进程间重配置。生命周期、QoS、SROS2 并不免除系统实时性与安全验证。
- Fig.3 使用 Fedora 34、6 核 i7-6800K 3.4 GHz、32 GB RAM、Rolling 2021-09-23 CycloneDDS；单发布者/订阅者目标 1 kHz，小于 8MB 的 intra-process 95 分位延迟低于 1ms；8MB 进程间约 7.85ms、发送 213 Hz。不是电机闭环或硬实时 SLA。
- 五个工业/研究案例基于访谈、代码和公司陈述，非随机对照性能试验。例如 OTTO 客户设施报告迁移后可扩展至 100+ 机器人、约 200 万小时运行与 150 万公里累计。

## 对 wiki 的映射

- [ROS2 2022 论文](../../wiki/entities/paper-ros2-macenski-2022.md)
