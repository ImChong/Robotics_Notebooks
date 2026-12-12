# VAD（VAD: Vectorized Scene Representation for Efficient Autonomous Driving · arXiv:2303.12077）｜固定一手资料核对

- **类型：** papers
- **一手原文：** <https://arxiv.org/pdf/2303.12077v3>
- **核对范围：** §3 向量化建模与规划、§4 开闭环协议、表 1–5 与限制。
- **核对日期：** 2026-12-12
- **通读：** 已完成

## 核对要点

表 1 在 nuScenes 验证集且不输入 ego status 时，VAD-Tiny / Base 的平均轨迹 L2 为 0.78 / 0.72，碰撞代理为 0.38 / 0.22。带 ‡ 的 Ego 状态结果是另行输入设置。

## 工程应用与适用边界

比较向量化建模时，固定自车状态输入、评测拆分和硬件；论文的 16.8 FPS 指 RTX 3090 上 Tiny。

nuScenes 开环碰撞代理不是真实道路安全率；论文另有闭环仿真，不与开环行混报。
