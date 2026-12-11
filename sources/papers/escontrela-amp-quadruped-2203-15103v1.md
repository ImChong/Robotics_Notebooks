# Adversarial Motion Priors Make Good Substitutes for Complex Reward Functions

- **作者：** Alejandro Escontrela、Xue Bin Peng、Wenhao Yu、Tingnan Zhang、Atil Iscen、Ken Goldberg、Pieter Abbeel。
- **原文：** [arXiv:2203.15103v1 PDF](https://arxiv.org/pdf/2203.15103v1)，8 页，SHA-256 `4006ac4917a3e15d8d7a3b63a8e23fcca2d140b5cee97970712a3555cdca045b`。
- **通读：** 已完成
- **核对范围：** §§ I–V、式 (1)–(4)、图 1–6、表 I–III 和附录；分别核对犬类动作重定向、判别器训练、域随机化、仿真奖励对照与真机步态过渡。
- **官方源码：** 作者 [escontra/AMP_for_hardware](https://github.com/escontra/AMP_for_hardware/tree/bfb0dbdcf32bdf83a916790bddf193fffc7e79b8)，根许可证 BSD 3-Clause。静态核对 README、`train.py`、A1 任务配置、`amp_on_policy_runner.py`、`amp_ppo.py` 和 `amp_discriminator.py`。仅核验 Isaac Gym 训练/回放链路，没有运行，也不据此认定论文的完整真机部署链路已公开。
