# gnobitab/RectifiedFlow

> 来源归档（repo）

- **代码：** <https://github.com/gnobitab/RectifiedFlow>
- **核对快照：** [`5a1fd4d`](https://github.com/gnobitab/RectifiedFlow/tree/5a1fd4dba8e5f99ae5b9ff9268eb473802f700be)
- **开放状态：** 已开源 `ImageGeneration/` 的 1-Rectified Flow 训练、Reflow 微调、单步蒸馏与 ODE 采样评测代码（PyTorch/JAX 实现），以及 `ImageTransfer/` 等子目录。
- **核对范围：** `ImageGeneration/main.py`、`ImageGeneration/run_lib.py`、`ImageGeneration/run_lib_pytorch.py`、`ImageGeneration/run_lib_reflow.py`。
- **通读：** 已完成

## 核心入口与模块

- 主入口：`ImageGeneration/main.py:main()` 按 `--mode` 分发到 `run_lib.train()` / `run_lib_pytorch.train()`（1-Rectified Flow 最小二乘速度场回归）、`run_lib_reflow.finetune_reflow()`（用已学 ODE 采样生成的耦合数据对微调 k-Rectified Flow 或单步蒸馏）与 `run_lib.evaluate()`（Euler `N=1` 与 RK45 ODE 采样评测 FID/IS/Recall）。

## 对 wiki 的映射

- [`wiki/entities/paper-rcl-ref-8c87d43c8563d21b1a7e-flow-straight-and-fast-learning-to-generate-and.md`](../../wiki/entities/paper-rcl-ref-8c87d43c8563d21b1a7e-flow-straight-and-fast-learning-to-generate-and.md)
