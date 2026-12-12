# unitree_legged_sdk：固定原文核对

- **类型：** 项目原文
- **固定原文：** <https://github.com/unitreerobotics/unitree_legged_sdk/blob/4539a6c10dfbc9781cea6fcb7d51bc6ddc6f71e1/README.md>
- **核对范围：** 固定发布快照，完整阅读 README.md、example/example_position.cpp、include/unitree_legged_sdk/udp.h，静态核对公开接口及范围。
- **通读：** 已完成

示例的控制回调从 UDP 缓冲取 LowState，再在输出阶段使用安全检查，接收、控制、发送由不同周期线程建立。

可核对示例与头文件接口，不声称阅读预编译库内部；对固件不同或采用 SDK2 的设备不做兼容性假定。
