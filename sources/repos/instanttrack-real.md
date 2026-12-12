# InstantTrack：物理重定向与真机部署分支

- **类型：** repo
- **链接：** <https://github.com/Huy-Quang-Dao/instantTrack/tree/fcc9bd8bd97f9689a081d246e8ab1f427a2a2fe1>
- **分支：** `instanttrack-blinkreactor`
- **许可：** 该快照根许可为 MIT；不覆盖上游资产和动作数据。
- **项目页：** [实机演示](../sites/instanttrack-real.md)
- **论文：** [arXiv:2612.09601v1](../papers/instanttrack-real-robot.md)
- **核对范围：** 固定提交的文件树、许可、`State_InstantTrack.cpp`、实机文档、公开实验说明和两份 48 段条件扫测表。仅做静态核对。
- **通读：** 已完成

- `results/real/README.md` 将 29.0% 的运动学基准标为较早的 34 段数据；26.9% 与 0.5% 来自 48 段的两套物理重定向，后两者才是同规模对照。
- `deploy/unitree_rl_lab/deploy/robots/g1_29dof/src/State_InstantTrack.cpp` 中，跟踪线程读取编码器和 IMU，组装带历史的观测，在 ONNX Runtime 推理后更新目标缓存；状态机循环把缓存写到低层命令。
- `results/real/README.md` 的 Hand-over 记录明确说明：视频中使用的静立控制器并未随该发布提供；切回公开 Velocity 控制器时曾发生一次向后跌倒。未在固定快照找到 ONNX 权重，不把导出脚本当作现成权重或可原样复现的视频配置。
