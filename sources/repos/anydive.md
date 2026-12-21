# AnyDive: Interruptible Voice Agents across Devices

- **原文：** [作者发布](https://github.com/jd-opensource/AnyDive)。
- **核对范围：** README 的平台矩阵、机器人示例、API 与 mock 检查。通读作者 README；对照模拟控制台入口，不等于审计整个仓库。
- **通读：** 已完成
- **复现边界：** LIBERO 可走 CPU/Mesa；RoboDojo 需要 NVIDIA GPU 与 Isaac Sim 5.1；ROSWorld 还需 RTX/Vulkan、QEMU 和外部场景资产。桌面端、手机端与机器人仿真不是同一套硬件验证。 未运行外部代码或模型。
- [固定版本的源码入口](https://github.com/jd-opensource/AnyDive/blob/e6c9c64167d2bded9086efecdc753cf6e1047db5/benchmarks/live/server.py)（静态核对，未执行）

## 客户端预览一手资料补录

- **核对范围：** 根 README 与平台矩阵、[桌面客户端 README](https://github.com/jd-opensource/AnyDive/blob/main/anydive/README.md)、[Android 配对指南](https://github.com/jd-opensource/AnyDive/blob/main/mobile_anydive/PHONE_EN.md)及下列两份发布说明；静态对照 Android 固定标签下三份会话和视觉入口，未运行安装包、模型或机器人。
- [macOS v0.1.0 Preview 5](https://github.com/jd-opensource/AnyDive/releases/tag/macos-v0.1.0-preview.5)：官方发布页记录提交 `6d8b30a`。设备端转写、云端任务模型、重新取图是三个不同边界。
- [Android v0.1.15 Preview 1](https://github.com/jd-opensource/AnyDive/releases/tag/android-v0.1.15-preview.1)：官方发布页记录提交 `0c0f36c`。配套 Mac 后端、只读和授权控制需区分；暂停不能逆转已完成的动作。
- 固定标签源码：[语音会话](https://github.com/jd-opensource/AnyDive/blob/android-v0.1.15-preview.1/mobile_anydive/realtime.py) · [手机控制会话](https://github.com/jd-opensource/AnyDive/blob/android-v0.1.15-preview.1/mobile_anydive/native/live.py) · [视觉规划入口](https://github.com/jd-opensource/AnyDive/blob/android-v0.1.15-preview.1/mobile_anydive/native/model.py)。

## 2026-12-21：RUA 语音中断的原始资料和源码核对

- 固定上游提交 [`955dde63`](https://github.com/jd-opensource/AnyDive/tree/955dde63ef96abfda9f7be5cab69378314e5a70e)；通读[根 README](https://github.com/jd-opensource/AnyDive/blob/955dde63ef96abfda9f7be5cab69378314e5a70e/README.md)、[评测 README](https://github.com/jd-opensource/AnyDive/blob/955dde63ef96abfda9f7be5cab69378314e5a70e/benchmarks/README.md)与 [ROSWorld 部署与演示说明](https://github.com/jd-opensource/AnyDive/blob/955dde63ef96abfda9f7be5cab69378314e5a70e/benchmarks/sim/rosworld/README.md)。[根许可证](https://github.com/jd-opensource/AnyDive/blob/955dde63ef96abfda9f7be5cab69378314e5a70e/LICENSE)是 Apache-2.0；外部仿真资产与模型服务仍按各自许可及访问条件。
- [`voice.py`](https://github.com/jd-opensource/AnyDive/blob/955dde63ef96abfda9f7be5cab69378314e5a70e/benchmarks/live/voice.py#L12-L141)：Realtime WebSocket 配置为 24 kHz PCM、服务端语音活动检测、仅转写、不触发语音模型回复。新的听写完成且任务版本仍一致，才调用控制台 `instruct`。
- [`server.py` 指令接收](https://github.com/jd-opensource/AnyDive/blob/955dde63ef96abfda9f7be5cab69378314e5a70e/benchmarks/live/server.py#L407-L471)、[协调器与执行](https://github.com/jd-opensource/AnyDive/blob/955dde63ef96abfda9f7be5cab69378314e5a70e/benchmarks/live/server.py#L652-L765)：由任务版本、模型请求编号和提交前复查共同限制旧动作；对在途计划执行位移补偿。代码路径静态核对；未运行仿真、无实测打断时延，未按宣传口径登记 GitHub 星标增长。
