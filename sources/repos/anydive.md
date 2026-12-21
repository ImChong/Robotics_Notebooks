# AnyDive: Interruptible Voice Agents across Devices

- **原文：** [作者发布](https://github.com/jd-opensource/AnyDive)。
- **核对范围：** README 的平台矩阵、机器人示例、API 与 mock 检查。通读作者 README；对照模拟控制台入口，不等于审计整个仓库。
- **通读：** 已完成
- **复现边界：** LIBERO 可走 CPU/Mesa；RoboDojo 需要 NVIDIA GPU 与 Isaac Sim 5.1；ROSWorld 还需 RTX/Vulkan、QEMU 和外部场景资产。桌面端、手机端与机器人仿真不是同一套硬件验证。 未运行外部代码或模型。
- [固定版本的源码入口](https://github.com/jd-opensource/AnyDive/blob/e6c9c64167d2bded9086efecdc753cf6e1047db5/benchmarks/live/server.py)（静态核对，未执行）

## 客户端预览一手资料补录

- **核对范围：** 根 README 与平台矩阵、[桌面客户端 README](https://github.com/jd-opensource/AnyDive/blob/main/anydive/README.md)、[Android 配对指南](https://github.com/jd-opensource/AnyDive/blob/main/mobile_anydive/PHONE_EN.md)及下列两份发布说明；静态对照 Android 固定标签下三份会话和视觉入口，未运行安装包、模型或机器人。
- **通读：** 已完成
- [macOS v0.1.0 Preview 5](https://github.com/jd-opensource/AnyDive/releases/tag/macos-v0.1.0-preview.5)：官方发布页记录提交 `6d8b30a`。设备端转写、云端任务模型、重新取图是三个不同边界。
- [Android v0.1.15 Preview 1](https://github.com/jd-opensource/AnyDive/releases/tag/android-v0.1.15-preview.1)：官方发布页记录提交 `0c0f36c`。配套 Mac 后端、只读和授权控制需区分；暂停不能逆转已完成的动作。
- 固定标签源码：[语音会话](https://github.com/jd-opensource/AnyDive/blob/android-v0.1.15-preview.1/mobile_anydive/realtime.py) · [手机控制会话](https://github.com/jd-opensource/AnyDive/blob/android-v0.1.15-preview.1/mobile_anydive/native/live.py) · [视觉规划入口](https://github.com/jd-opensource/AnyDive/blob/android-v0.1.15-preview.1/mobile_anydive/native/model.py)。
