# AnyDive: Interruptible Voice Agents across Devices

- **原文：** [作者发布](https://github.com/jd-opensource/AnyDive)。
- **核对范围：** README 的平台矩阵、机器人示例、API 与 mock 检查。通读作者 README；对照模拟控制台入口，不等于审计整个仓库。
- **通读：** 已完成
- **复现边界：** LIBERO 可走 CPU/Mesa；RoboDojo 需要 NVIDIA GPU 与 Isaac Sim 5.1；ROSWorld 还需 RTX/Vulkan、QEMU 和外部场景资产。桌面端、手机端与机器人仿真不是同一套硬件验证。 未运行外部代码或模型。
- [固定版本的源码入口](https://github.com/jd-opensource/AnyDive/blob/e6c9c64167d2bded9086efecdc753cf6e1047db5/benchmarks/live/server.py)（静态核对，未执行）
