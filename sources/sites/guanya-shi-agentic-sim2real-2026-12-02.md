# 石冠亚：从 Sim2Real 1.0–4.0 到 Agentic Sim2Real | Guanya Shi on Agentic Sim2Real

- **原帖：** [Guanya Shi，2026-12-02](https://x.com/GuanyaShi/status/2127958681845113319) · [同帖公开镜像](https://teapawt.org/GuanyaShi/status/2127958681845113319)。
- **一手上下文：** [CVPR 2025 演讲原始幻灯片](https://opendrivelab.github.io/CVPR2025/Guangya_Shi_From_Sim2Real_1.0_to_4.0_for_Humanoid_Whole-Body_Control.pdf) · [被引用工作的团队技术报告](https://cleo.blog/)。
- **核对范围：** 2026-12-03 通过同帖 ID 镜像读完作者正文和所引作者帖；比对演讲中的阶段定义、[具身纪元正文转载的同帖配图](https://mp.weixin.qq.com/s/pgPyuAB3yaYDZCWeP8pCLQ)及 Cléo 报告中的开发与部署边界。此处「已完成」仅指原帖正文，不指全套幻灯片或视频。
- **通读：** 已完成

作者对比了两种分配计算的方式：MPC 在部署时在线求解；仿真强化学习把大量搜索移到训练期，将计算结果摊销到策略参数中。他将 Cléo 看作相似分工的扩展：智能体在开发期搜索控制方案，部署时由轻量学生执行实时技能。作者提议多探索自上而下开发实时技能的方式，这是一种研究视角，不是正式版本标准或实证排名。配图明确将智能体仿真与智能体开发策略列为新版 4.0，经典控制仍可作为开发工具。旧演讲的 4.0 强调离线学习与在线求解的组合，两者应区分。

**对 Wiki 的映射：** [Sim2Real](../../wiki/concepts/sim2real.md) · [Cléo](../../wiki/entities/cleo-robot-dev-agent.md)。
