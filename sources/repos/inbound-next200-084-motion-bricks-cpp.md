# motion-bricks.cpp（C++/GGML 本地 MotionBricks 运行时）｜固定一手资料核对

- **类型：** repos
- **一手原文：** <https://github.com/localai-org/motion-bricks.cpp/blob/5d84b64e756c5a5241ee419f0afec4c1ad32c541/README.md>
- **核对范围：** 固定文档的 C ABI、权重策略、动画/物理两渲染路径、CPU/Vulkan parity 与许可。
- **核对日期：** 2026-12-12
- **通读：** 已完成

## 核对要点

固定 README 把路径分为 MotionBricks 动画、GGML SONIC＋MuJoCo 物理，以及两种模型共享的 opaque handle 入口。已有 mb_agent_plan_batch 可给共享模型的多 agent 规划，不表示一次状态预测就会完成真实跟踪。

## 工程应用与适用边界

对接时分别检查骨架 34 关节的顺序、动画缓冲和可选物理后的跟踪结果；先使用 reference 对照接口。

CPU/Vulkan parity 与 MuJoCo 演示都不是机器人硬件闭环实验；源码和权重遵循不同许可。
