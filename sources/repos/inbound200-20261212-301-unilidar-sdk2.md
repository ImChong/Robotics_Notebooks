# UniLidar SDK（L1 / L2）：固定原文核对

- **类型：** 项目原文
- **固定原文：** <https://github.com/unitreerobotics/unilidar_sdk2/blob/0e3c51f512e6b8ff60b8c32f160b412cb48445c2/README.md>
- **核对范围：** 固定发布快照，完整阅读 README.md，静态核对公开接口及范围。
- **通读：** 已完成

官方 SDK2 根文档明确该仓支持 L2，分别给出 C++、ROS、ROS2 入口，L 和 I 坐标轴平行但原点不同。

与另仓 L1 的传输接口或安装系不能混用；数据手册中的平移值是该型号定义，不可扩展应对其他硬件。
