# Forget-Me-Not: Long-horizon Visual Memory for Humanoid Control with Large-Scale Reinforcement Learning

- **类型：** paper
- **作者：** Nico Bohlinger、Jan Peters、Carmelo Sferrazza
- **机构：** 达姆施塔特工业大学、亚马逊前沿人工智能与机器人团队（Amazon FAR）
- **论文：** [arXiv v1](https://arxiv.org/abs/2612.12774v1) · [HTML](https://arxiv.org/html/2612.12774v1) · [PDF](https://arxiv.org/pdf/2612.12774v1)
- **日期：** 2026-12-08
- **项目页：** [演示](https://forget-me-not-rl.github.io/)｜[归档](../sites/forget-me-not.md)
- **代码：** [Amazon FAR](https://github.com/amazon-far/forget-me-not)｜[归档](../repos/forget-me-not.md)
- **核对范围：** arXiv v1 正文与附录：双频控制、长期池与淘汰掩码、里程计监督、PPO 预算、消融、等待扩展、表 I 真机分母与附录 H 测量方式。
- **通读：** 已完成

## 技术摘录

1. §III-A/B 将帧率和动作频率分开，以固定大小长期池保留部分早期观测，而不是持续增大上下文。对应详情页「核心机制」。
2. §III-D/E 用当前身体坐标解释旧条目；训练允许旧记忆跨 rollout 存在，但梯度只覆盖当前 rollout。对应详情页「核心机制」。
3. §IV-F/G、附录 F/H 区分删记忆与改位姿、终点漂移与整段跟踪、仿真长等待与真机试验。对应详情页「评测与对比」「局限与风险」。

详见 [Forget-Me-Not 详情](../../wiki/entities/paper-forget-me-not.md)。
