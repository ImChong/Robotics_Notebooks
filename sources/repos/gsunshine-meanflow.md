# Gsunshine/meanflow

> 来源归档（repo）

- **代码：** <https://github.com/Gsunshine/meanflow>（另有 PyTorch 版本 <https://github.com/Gsunshine/py-meanflow>）
- **核对快照：** [`d70cb55`](https://github.com/Gsunshine/meanflow/tree/d70cb55159c871900201f32d4822fd413bb78f6c)
- **开放状态：** 已开源作者团队（Zhengyang Geng 等）官方 JAX MeanFlow ImageNet 实验代码、训练配置与采样评测脚本。
- **核对范围：** `README.md`、`main.py`、`train.py`、`meanflow.py`、`utils/sample_util.py`。
- **通读：** 已完成

## 核心入口与模块

- 主入口：`main.py` 解析配置并调用 `train.train_and_evaluate(config, workdir)`；核心模型模块 `meanflow.py` 封装 `MeanFlow`（基于 `models/models_dit.py`），在单步前向中调用 `jax.jvp` 计算平均速度场全导数 `du/dt` 并经 `stop_gradient` 拟合 MeanFlow 恒等式目标；评测期由 `utils/sample_util.py:generate_fid_samples()` 支持 1-NFE 与少步采样。

## 对 wiki 的映射

- [`wiki/entities/paper-rcl-ref-ce6916f81594a9c4c73f-mean-flows-for-one-step-generative-modeling.md`](../../wiki/entities/paper-rcl-ref-ce6916f81594a9c4c73f-mean-flows-for-one-step-generative-modeling.md)
