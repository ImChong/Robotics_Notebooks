# reactive_diffusion_policy（RDP 代码仓）

> 来源归档（ingest；已核对源码入口）

- **类型：** repo / research-code
- **官方仓库：** <https://github.com/xiaoxiaoxh/reactive_diffusion_policy>
- **核对快照：** [`824c5e8`](https://github.com/xiaoxiaoxh/reactive_diffusion_policy/tree/824c5e8cf1462de6e289a319c16c7b59ccaa3837)
- **论文：** <https://arxiv.org/abs/2503.02881>
- **入库日期：** 2026-10-05
- **核对范围：** `train.py`、`eval_real_robot_flexiv.py`、`reactive_diffusion_policy/workspace/train_at_workspace.py`、`reactive_diffusion_policy/policy/latent_diffusion_unet_image_policy.py`。
- **通读：** 已完成
- **一句话说明：** RDP 官方实现，包含 Asymmetric Tokenizer（`TrainATWorkspace`）与慢快潜扩散策略（`LatentDiffusionUnetImagePolicy`）训练及真机部署入口。

## 核心入口与模块

- 训练两阶段：`train.py:main()` 通过 Hydra 分发至 `TrainATWorkspace`（先训不对称触觉 tokenizer）与 `TrainDiffusionUnetImageWorkspace`（冻结 AT 后以 `LatentDiffusionUnetImagePolicy.compute_loss()` 训练慢扩散策略）。
- 闭环评测：`eval_real_robot_flexiv.py:main()` 加载 EMA 模型，注入 normalizer 与 `num_inference_steps=8` 后调用 `env_runner.run(policy)`，由慢策略低频输出 latent chunk 并由快策略 `at` 结合实时触觉/力观测逐动作步解码执行。

## Wiki 映射

- [RDP 实体页](../../wiki/entities/paper-sa-2503-02881-reactive-diffusion-policy-slow-fast-visual-tacti.md)
- [TactAR APP 源码归档](./tactar-app.md)
- [论文来源归档](../papers/reactive_diffusion_policy_2503_02881.md)
