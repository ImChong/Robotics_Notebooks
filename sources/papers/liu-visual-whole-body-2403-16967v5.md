# Visual Whole-Body Control for Legged Loco-Manipulation

- **作者：** Minghuan Liu、Zixuan Chen、Xuxin Cheng、Yandong Ji、Rizhao Qiu、Ruihan Yang、Xiaolong Wang。
- **原文：** [arXiv:2403.16967v5 PDF](https://arxiv.org/pdf/2403.16967v5)，24 页，SHA-256 `43338e4a32962c3145b4b6c64baa01d5c4eb6dbb6d987d3ff2931bcf23e5ef8d`。[作者项目页](https://wholebody-b1.github.io/)。
- **通读：** 已完成
- **核对范围：** §§1–5 与附录 A–J，重点核对三段训练、低层手臂 IK、真机图 7 的连续重试口径、表 1 仿真结果、附录 G 的组件时序与附录 I 的失败条件。正文和附录的仿真物体数分别写 33 和 34，不用一个值覆盖另一个。
- **代码：** 项目页指向 [Ericonaldo/visual_wholebody](https://github.com/Ericonaldo/visual_wholebody/tree/869104c31953718f30ad20675e5291fcb5c5ea23) 固定快照；根 LICENCE 写明 CC BY-NC 4.0。静态核对 `high-level/train_multi_bc_deter.py`、`learning/dagger_trainer.py` 和 `envs/b1z1_base.py`；公共训练链路不代表论文完整真机部署栈。本次未运行训练、评测或硬件。
