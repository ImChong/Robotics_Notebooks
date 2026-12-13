# REVEAL: Agentic In-Hand Manipulation for Visual Exploration

- **原文：** [arXiv v1](https://arxiv.org/abs/2612.16866v1) · [PDF](https://arxiv.org/pdf/2612.16866v1) · [HTML](https://arxiv.org/html/2612.16866v1) · [作者资料](https://reveal-inhand.github.io/)
- **通读：** 已完成
- **范围：** arXiv v1 正文与相关实验附录，重点核对仿真与真机结果、初始帧对照。
- **作者/维护方：** Jiaju Yin、Ke Zhang、Zhenhui Zhang 等（港科大广州、BrainCo、CMU）。

## 核对记录

- 方法：高层智能体决定旋转方向、时长和最终展示姿态；低层用抗遮挡位姿估计及本地控制持续跟踪，等待高层决策时仍托住物体。
- 实验或发布证据：6 种仿真物体平均成功率 70.4%，最强对照 44.2%；真机 Revo3 与 RealSense D405 上，4 种物体各测 20 次，70/80 对最强对照 53/80，成功要求无掉落且姿态误差在 15° 内。
- 边界：低层策略按物体训练，不代表对从未见过的对象泛化；遮挡过多或标记不清会影响估计。项目演示不代表公开训练代码。
