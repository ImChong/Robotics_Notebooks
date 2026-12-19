# Hybrid Analytic Differentiability for Physics Simulation

- **作者：** Eliot Xing（Carnegie Mellon University，工作在 NVIDIA 实习期间完成）、Eric Heiden、Miles Macklin（NVIDIA）。
- **原文：** [arXiv v1](https://arxiv.org/abs/2612.29429v1) · [完整 PDF](https://arxiv.org/pdf/2612.29429v1)，2026-12-17。
- **核对范围：** 官方 v1 27 页，正文 §1–6、附录 A–C、图 1–8 和表 1–2。另通读背景文献 [SuperMimic v3](https://arxiv.org/pdf/2610.28480v3) 正文和附录 A–G。两者都使用梯度，但梯度来源分别是物理步和数据拟合模型。
- **通读：** 已完成
- **实现：** 固定 MuJoCo Warp `e0dedc0b22b5ed59d4de7940fd3c308792b2414a`，静态核对 [规则注册](https://github.com/google-deepmind/mujoco_warp/blob/e0dedc0b22b5ed59d4de7940fd3c308792b2414a/mujoco_warp/_src/backward/__init__.py)、[Tape 封装](https://github.com/google-deepmind/mujoco_warp/blob/e0dedc0b22b5ed59d4de7940fd3c308792b2414a/mujoco_warp/_src/diff.py)、[步进反传与支持判定](https://github.com/google-deepmind/mujoco_warp/blob/e0dedc0b22b5ed59d4de7940fd3c308792b2414a/mujoco_warp/_src/backward/forward.py)及约束伴随求解。没有用论文实验结论替代公开版本接口支持检查。
- **复现边界：** 论文 16 项均为仿真优化；性能只对应给定配置，未运行源码、GPU 基准或真机。
