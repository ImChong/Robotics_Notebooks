# HKUST-Aerial-Robotics/gnss_comm：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/HKUST-Aerial-Robotics/gnss_comm
- **入库日期：** 2026-12-10
- **核对范围：** README.md 与 package.xml 全文、CMake 配置及 GNSS 工具实现的入口与许可声明。
- **通读：** 已完成
- **核对的提交：** `a2035fec1cc427bba184d25ff1fde8dcf23c9ce1`
- **README：** https://github.com/HKUST-Aerial-Robotics/gnss_comm/blob/a2035fec1cc427bba184d25ff1fde8dcf23c9ce1/README.md
- **维护方短描述：** Basic definitions and utility functions for GNSS raw measurement processing
- **文档段落：** 入门指引
- **构建与边界：** README 的 ROS Kinetic/C++11 工作流构建的是供其他节点调用的 C++ 库，而非单独运行的融合节点。CMake 先生成星历、原始观测、定位解等消息，再编译库并链接 catkin 和 Glog；库还依赖 Eigen。源码提供跨卫星系统编号转换，维护代码基于 RTKLIB 的部分保留上游声明。未执行 ROS 构建或传感器评测。
- [源码入口](https://github.com/HKUST-Aerial-Robotics/gnss_comm/blob/a2035fec1cc427bba184d25ff1fde8dcf23c9ce1/CMakeLists.txt)
- [边界证据](https://github.com/HKUST-Aerial-Robotics/gnss_comm/blob/a2035fec1cc427bba184d25ff1fde8dcf23c9ce1/src/gnss_utility.cpp)
