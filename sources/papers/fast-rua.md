# Fast-RUA: Post-Training a Real-Time Robot-Use Agent

- **类型：** paper
- **作者：** Yanjiang Guo 等，星动纪元 RobotEra RUA 团队，指导老师 Jianyu Chen。
- **版本：** arXiv:2612.06021v1，2026-12-03 16:30 UTC（北京时间 12-04）。
- **原文：** [摘要](https://arxiv.org/abs/2612.06021v1) · [HTML 全文](https://arxiv.org/html/2612.06021v1) · [PDF](https://arxiv.org/pdf/2612.06021v1)
- **项目：** [官方项目页和真机演示](https://roboterax.github.io/Fast-RUA/)
- **通读：** 已完成

## 核对记录

§3 定义持续 Python 会话、视觉反馈和动作工具接口；机器人 SFT 与 VQA 等量混合，但两种样本采用不同推理格式。LIBERO 上每个初态采 8 个回合，使用二元终局奖励，混合成功与失败的组才进入 GRPO 更新。§4 将 RoboDojo 拾取、LIBERO 训练曲线、留出 RoboLab 和 FR3 实测分开报告；表 1 的通用 VQA 评估使用单独的联合 SFT 检查点。§5 的局限包括高频控制不适合以离散工具回合实现，以及遮挡和相机标定漂移。
