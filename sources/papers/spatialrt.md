# SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation

- **类型：** paper
- **作者或维护者：** Xukun Qin、Pingrui Zhang、Haotian Wang 等
- **机构：** 上海人工智能实验室 IPEC
- **核对范围：** arXiv v1；论文 §§3–6 的缓存机制、性能对照和仿真任务。重点核对已完成，完整正文与所需补充材料尚未全部逐节审阅。
- **通读：** 未完成
- **原文：** [摘要](https://arxiv.org/abs/2612.14607v1) · [PDF](https://arxiv.org/pdf/2612.14607v1) · [HTML](https://arxiv.org/html/2612.14607v1)
- **项目页：** https://spatialrt.com/
- **官方仓：** https://github.com/xkqin/SpatialRT/tree/db4454b0f568308ca4ecc3bc36ad6dcdfb256e5a

## 核心摘录

1. 离线烘焙静态几何和照明到 Scene Capsule；仿真器推进动态状态，SplitSpace 从 GPU 缓存按深度合成静态场景与动态机器人、物体，生成相机观测。 补充表 9 中 RTX 4090 静态场景加 ESDF 为 1,007,072 FPS；同卡加 11 链接机器人为 405,913 FPS。 对 wiki 的映射：[核心原理](../../wiki/entities/paper-spatialrt.md#核心原理)。
2. 作者在特定单卡测试报告最多 65,535 个并行环境、约 101 万渲染帧/秒。渲染吞吐、物理仿真吞吐与闭环训练耗时是不同指标，不能互换。 对 wiki 的映射：[评测与证据](../../wiki/entities/paper-spatialrt.md#评测与证据)。
3. 共享缓存利好许多环境复用同一静态场景的条件，不等于任意场景、任意 GPU 或实际训练都能提速 200 倍。 对 wiki 的映射：[局限与风险](../../wiki/entities/paper-spatialrt.md#局限与风险)。
