# BrainCo RevoHuman SDK

- **官方仓库：** <https://github.com/BrainCoTech/brainco-revohuman-sdk>
- **固定提交：** [7a96af22](https://github.com/BrainCoTech/brainco-revohuman-sdk/tree/7a96af22f2aac3e4a15ebcb65eb73c93c137eae3)
- **机构：** 强脑科技（BrainCo）
- **产品：** <https://braincotech.github.io/brainco-revohuman-sdk/revohuman/>
- **报告：** <https://braincotech.github.io/brainco-revohuman-sdk/techreport/#report>
- **通读：** 已完成
- **核对范围：** 固定提交 README、Apache-2.0 LICENSE、递归 217 项树、英文手册总览及核心章节（录制、时钟、ROS2、模拟展示、参考手册的采集接口及数据语义）、examples/kit_quickstart.py、read_frames.py、pair_and_record.py，ROS2 与模拟入口；GitHub Releases 元数据。核心 SDK 以编译模块分发，未读不可见核心实现，未安装或连接设备。
- **核验日期：** 2026-12-25

Python SDK [v0.1.4](https://github.com/BrainCoTech/brainco-revohuman-sdk/releases/tag/v0.1.4)：Ubuntu 22.04、CPython 3.10、x86_64/aarch64；ROS2 Humble 可选，核心 SDK 和驱动为平台 wheel（x86_64 SDK 8,592,334 bytes），源码包包含模型、示例、ROS2、可视化、文档。C SDK 文档为 [0.2.0](https://github.com/BrainCoTech/brainco-revohuman-sdk/releases/tag/c-sdk-v0.2.0)，Linux glibc ≥2.34，C99 headers + 二进制库；公开代码覆盖 P1/PTV1 采集集成，不等于 PTVE1 整套头部传感器与全部 CoMaR 标注流水线或训练策略已开放。

实际例程：`open_kit(product)` → 基站几何检查 → `kit.synchronizer().subscribe().recv()` → `kit.recorder().start()` → `handle.stop()`；另一例程 `GloveManager.connect` 双手与 `BimanualSynchronizer(mode="interpolate")`，TopicRecorder 分通道写 MCAP，可通过 recording.open 回读。frame.joints_deg 21 角度（°），TrackerPose 米及 wxyz，双手 `skew_ns` 表示采样时差，独立触觉 sample_wall_ns（可能晚于同帧角度 3–9 ms）不能用 recv_wall_ns 或 MCAP log_time 对齐。硬件同步失败默认 1 ms 配对门槛、超窗不输出；注意有效位和 generation、tracker 遮挡 pose=None。P1 手册约 250 Hz 腕 Tracker 不等于报告三追踪器 125 Hz。手套与 Tracker 为单进程占用。

基站移动后需重标定，有盲区；恢复视线时原始姿态可能跳 2–3.5 cm、约 30°；SDK latest/delta 平滑 0.3–1.6 s，而录制和 ROS 主题保留原始姿态。静态源码检查不证明采集时延、触觉标定或真实机器人表现。
