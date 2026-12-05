# Apollo World: Building Driveable Worlds at Scale

- **类型：** 技术报告一手来源归档（不转存全文）
- **机构：** 百度（Baidu）Apollo World 团队
- **作者：** Chao Ban、Yangyang Chang、Kai Cheng 等；Appendix A 列贡献者及项目负责人 Liang Wang、Ze Yang。
- **版本：** arXiv:2611.36445v1，2026-11-26
- **论文：** [摘要与版本](https://arxiv.org/abs/2611.36445v1) · [全文 HTML](https://arxiv.org/html/2611.36445v1) · [PDF](https://arxiv.org/pdf/2611.36445v1)
- **项目：** [官方入口核对](../sites/apollo_world.md)
- **核对日期：** 2026-12-05
- **核对范围：** v1 正文 §1–7（参与者生成与响应、因果多传感器生成、高斯重建及连续闭环），Tables 1–10、相关图注、Appendix A 和参考文献。
- **通读：** 已完成

## 原文核对摘要

1. §2 将场景初始化/补全和动态响应分开。生成器用少步 MeanFlow 补齐参与者历史和目标；动态模型按参与者类型将响应量化为 2,048 项动作词表中的短轨迹。运行时校验不通过时可临时转给轻量规划器。Table 2 的 RFT 相对 SFT 降低离线碰撞率，但提高 ADE，指标并不同向；Table 3 是反应式参与者与固定回放在仿真中的对照。
   **对 wiki 的映射：** 交通行为建模、回放对照和兜底边界。
2. §3 以地图布局/代理状态或重建高斯渲染为条件，用同一 DiT 生成针孔相机、鱼眼相机和 LiDAR 序列。训练从双向 Flow Matching 经因果 Diffusion Forcing，转到 Self Forcing 配合 DMD，再对高斯条件路径做端到端微调。Table 7 中从 35 步到 4 步是去噪步数变化，不是端到端加速倍率。
   **对 wiki 的映射：** 多传感器生成、训练阶段与质量权衡。
3. §4–5 用实采日志构建背景、自车和可移动前景的分解高斯表示，以共用几何分别渲染相机和 LiDAR；逐路段重建、重叠融合支持连续行程。自车栈从合成观测输出控制，车辆动力学推进状态再反馈。Table 10 是十段 nuScenes 交替留帧渲染评测，不是自动驾驶策略验收结果。
   **对 wiki 的映射：** 重建与控制闭环，区分几何质量、驾驶结果和长程演示。

## 对 wiki 的映射

- [Apollo World 独立论文节点](../../wiki/entities/paper-apollo-world.md)
