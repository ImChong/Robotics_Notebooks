# SpatialRT: Over 200× Acceleration for Photorealistic Embodied Simulation

- **类型：** paper
- **作者或维护者：** Xukun Qin、Pingrui Zhang、Haotian Wang 等
- **机构：** 上海人工智能实验室、西北工业大学
- **核对范围：** arXiv v1 正文 §§1–6、附录 A–F（CUDA 算法、资源切分、几何与动力学一致性、桌面/数据中心吞吐、UE 迁移验证），核对表 9 数值与源代码内核顺序。
- **通读：** 已完成
- **原文：** [摘要](https://arxiv.org/abs/2612.14607v1) · [PDF](https://arxiv.org/pdf/2612.14607v1) · [HTML](https://arxiv.org/html/2612.14607v1)
- **项目页：** https://spatialrt.com/
- **官方仓：** https://github.com/xkqin/SpatialRT/tree/db4454b0f568308ca4ecc3bc36ad6dcdfb256e5a

## 核心摘录

1. 离线烘焙静态几何和照明到 Scene Capsule；仿真器推进动态状态，SplitSpace 从 GPU 缓存按深度合成静态场景与动态机器人、物体，生成相机观测。 补充表 9 中 RTX 4090 静态场景加 ESDF 为 1,007,072 FPS；同卡加 11 链接机器人为 405,913 FPS（128×128、8,192 环境）；两行数值的分辨率和环境数不同。 对 wiki 的映射：[核心原理](../../wiki/entities/paper-spatialrt.md#核心原理)。
2. 作者在特定单卡测试报告最多 65,535 个并行环境、约 101 万渲染帧/秒。渲染吞吐、物理仿真吞吐与闭环训练耗时是不同指标，不能互换。 对 wiki 的映射：[评测与证据](../../wiki/entities/paper-spatialrt.md#评测与证据)。
3. 共享缓存利好许多环境复用同一静态场景的条件，不等于任意场景、任意 GPU 或实际训练都能提速 200 倍。每步改变背景照明、连续软体和精细镜面光学也超出该缓存方案的主要适用范围。 对 wiki 的映射：[局限与风险](../../wiki/entities/paper-spatialrt.md#局限与风险)。
