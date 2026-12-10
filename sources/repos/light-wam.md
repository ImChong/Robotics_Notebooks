# L1ziang/Light-WAM

> 来源归档（repo）

- **代码：** <https://github.com/L1ziang/Light-WAM>
- **核对快照：** [`db7d05e`](https://github.com/L1ziang/Light-WAM/tree/db7d05e724f3eac2d4f0c9c3ac727fe93a44d727)
- **论文：** <https://arxiv.org/abs/2606.08242>（CoRL 2026）
- **开放状态：** 已开源训练与评测源码、缓存预计算脚本、LIBERO/RoboTwin2.0/真机部署入口及训练配置。
- **核对范围：** `README.md`、`scripts/train.py`、`src/lightwam/{runtime.py,trainer.py,models/wan22/lightwam.py}`、`experiments/libero/eval_libero_single.py`。
- **通读：** 已完成

## 核心入口与模块

- 训练主入口：`scripts/train.py:main()` → `lightwam.runtime.run_training(cfg)` → 构建 `LightWAM`（冻结 `Wan2.1-T2V-1.3B` + LoRA + 稀疏 WAM adapter）并启动 `Wan22Trainer`，每步调用 `LightWAM.training_loss()` / `_training_loss_state_fusion()` 联合计算 2× 下采样视频流匹配损失与 StateFusion 动作回归损失。
- 评测/推理入口：`experiments/libero/eval_libero_single.py:run_single_episode()` 定期调用 `_predict_action_chunk()` → `LightWAM.infer_action()` 经一次视觉与状态上下文编码（无需未来视频 rollout）单次前向解码出 `action_horizon` 动作块。

## 对 wiki 的映射

- [`wiki/entities/paper-rcl-2606-08242-light-wam-efficient-world-action-models-with-sta.md`](../../wiki/entities/paper-rcl-2606-08242-light-wam-efficient-world-action-models-with-sta.md)
