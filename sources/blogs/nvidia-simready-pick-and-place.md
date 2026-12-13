# Build a Robot Pick-and-Place Simulation with SimReady Assets

> 来源归档（NVIDIA 官方教程）

- **原文：** <https://huggingface.co/blog/nvidia/simready-assets-robot-pick-and-place>
- **资产目录：** <https://huggingface.co/spaces/nvidia/simready-central>
- **规范：** [SimReady Foundation v2026.04.0](https://nvidia.github.io/simready-foundation/2026.04.0/guides/getting_started.html)
- **通读：** 已完成
- **对应节点：** [NVIDIA SimReady Central](../../wiki/entities/nvidia-simready-central.md)

教程使用 UR17G、Robotiq 2F-140 和饮料罐，下载完整资产包后组装机械臂与夹爪，检查关节并配置抓放控制。教程引用 Robot-Body 4.0.0 与 Robot-Gripper 3.0.0 两份验证报告。报告中的 PhysX 关节驱动检查不等于组装后的抓取任务已经通过；教程还在最终场景中检查实际运动与抓放行为。该演示没有给出策略训练或真机成功率，无本地运行复核。
