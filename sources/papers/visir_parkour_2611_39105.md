# ViSiR-Parkour: Visual Sim-to-Real Locomotion for Scalable and Generalizable Legged Robot In-the-Wild Parkour

- **作者：** Haitong Wang、Souren Pashangpour、Matthew Lisondra、Yaseen Rehman、Goldie Nejat
- **机构：** 多伦多大学（University of Toronto）ASBLab
- **原文：** [arXiv:2611.39105v1](https://arxiv.org/abs/2611.39105v1) · [PDF](https://arxiv.org/pdf/2611.39105v1)，2026-11-28
- **项目：** [项目、视频与交互演示记录](../sites/visir-parkour.md)
- **核对范围：** v1 PDF 正文 I–VIII（相关工作、Algorithm 1、训练、部署、仿真和真机及局限），Tables I–VII、图注与参考文献。
- **通读：** 已完成

1. §III–V：37 种原子地形加组合地形；PATR 根据最近通过率重新分配仿真机器人，学生结合 DAgger 和 PPO。对应节点的训练与课程机制。
2. §V–VII：Unitree A2 前向、下向双目通过 LAS2-L 生成度量深度，不用真机策略微调；不等于取消动力学随机化或取消独立感知前端。对应部署流。
3. Tables V、VII：仿真留出地形和真机定量对照是不同实验；野外视频另属于定性案例。对应评测与风险。
