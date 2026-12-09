# NVIDIA Mega：在工业设施数字孪生中测试多机器人车队

- **原文：** <https://developer.nvidia.com/blog/simulating-robots-in-industrial-facility-digital-twins/>
- **作者与日期：** Ashley Malqui（NVIDIA），2025-03-31
- **核对范围：** 2026-12-09 核对原文正文、图 1–6 图注及 Get started；涵盖车队管理、机器人容器与执行/感知接口、World Simulator、Sensor RTX、Scheduler。未运行蓝图或验证车队级性能。
- **通读：** 已完成

## 核对结论

- Mega 是工业数字孪生的多机器人验证蓝图；它不是单机策略训练器、单策略评测任务库或现场部署必选组件。
- 参考流程中，车队管理器以 VDA5050 与机器人软件通信。容器中的控制软件通过 ROS 2 接口消费传感数据、发出控制命令；OpenUSD 场景状态由世界模拟器维护。
- Sensor RTX 支持相机、雷达、LiDAR 的传感仿真。Scheduler 管理各组件的时间、不同频率、模拟延迟及生产者–消费者依赖。这些描述并不证明真实车队吞吐、时延或安全性。

## 对 wiki 的映射

- [NVIDIA Physical AI 工具链技术地图](../../wiki/overview/nvidia-physical-ai-toolchain-technology-map.md)
