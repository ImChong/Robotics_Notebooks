# Robotic World Model

- **类型：** 论文原文
- **arXiv 与版本：** <https://arxiv.org/abs/2501.10100v5>
- **PDF：** <https://arxiv.org/pdf/2501.10100v5>

- **通读：** 已完成
- **核对范围：** 通读 arXiv:2501.10100v5 正文第 1–6 节、算法 1、表 1 与附录 A.1–A.5

## 原文核对

- 表 1 的真机跟踪奖励为 MBPO-PPO 0.90±0.04，高保真模拟器 PPO 为 0.90±0.03。附录 A.4 说明世界模型在线微调在单个仿真环境中完成，真机用于零样本部署，在线训练平均发生超过 20 次失败。
- 双自回归学习同时处理跨时间滚动和单步状态的随机性，使用模拟轨迹优化策略。噪声与部分可观测性是单独评测因素。
- 对应条目：[Robotic World Model](../../wiki/entities/paper-sa-2501-10100-robotic-world-model-a-neural-network-simulator-f.md)
- 官方项目页核查：[sa-2501-10100-robotic-world-model-a-neural-network-simulator-f-project](../sites/sa-2501-10100-robotic-world-model-a-neural-network-simulator-f-project.md)。
