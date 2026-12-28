# Microduck Obstacle Avoidance: A Sim2Real Workflow with Isaac Lab and Newton

- **类型：** blog / 官方 NVIDIA 社区教程
- **原文：** https://huggingface.co/blog/nvidia/microduck-obstacle-avoidance
- **作者：** Oluwaseun Doherty、Oyindamola Omotuyi、Richard（AntRi31）
- **发布：** 2026-11-24
- **核对范围：** 实际下载 HTML（195064 bytes），通读 TL;DR、引言、§1–7、图1–5 图注、命令、资源及致谢；没有逐帧复核嵌入视频。固定源码另见归档。
- **通读：** 已完成

教程将避障与行走分层；针对 VL53L5CX 模拟 15 Hz 的 8×8 ToF 深度、安装、噪声和缺失值；PPO 上层 actor 50 Hz，输出前向、侧向与偏航残差，冻结下层步态；域随机化、多种障碍物布局。给出 16384 环境 ×1500 迭代配置，也报告 DGX Spark 4096 环境 ×3000 更新约六小时。仿真回放导出后，笔记本运行导航 ONNX，机器人运行同一 walking policy。真机视频图注标记策略转向和人工介入，没有公布成功率；未独立训练或上机。

- **数据：** [SimReady 资产固定修订](https://huggingface.co/datasets/nvidia/simready-assets/tree/9d4556bfe80868c1d27a7a7ba1c2774e63e8cedd)；未下载资产，不能声称已复现实验。
- **对 wiki 的映射：** [Microduck 避障教程](../../wiki/entities/article-nvidia-microduck-obstacle-avoidance.md)
