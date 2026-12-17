# PHASE: History-Aware Perception for Memory-Dependent Robot Manipulation

- **作者／维护者：** Zhiwei Yang、Qingda Hu 等
- **原文：** https://arxiv.org/html/2612.24579v1
- **核对范围：** arXiv v1 摘要及公开全文中的方法与结果；未逐段核对全部附录。
- **通读：** 未完成

## 阅读记录

- 方法：冻结辅助编码器将历史写入缓存；当前帧读取历史并调制本体视觉 token。
- 结果：RMBench 中 PHASE-QwenOFT 平均成功率 77.1%；xArm7 四个记忆任务上，X-VLA 20.0%→72.5%。
- 适用边界：缓存不能恢复从未观测到的事件；真机结果限论文所测任务与平台。

[独立详情](../../wiki/entities/paper-phase.md) · [项目页](https://phase-policy.github.io/)
