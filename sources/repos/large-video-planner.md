# buoyancy99/large-video-planner

> 来源归档（repo）

- **代码：** <https://github.com/buoyancy99/large-video-planner>
- **核对快照：** [`2f2cce7`](https://github.com/buoyancy99/large-video-planner/tree/2f2cce7a511e5d6741e193207e7c034c7036d219)
- **论文：** <https://arxiv.org/abs/2512.15840> · [项目页](https://www.boyuan.space/large-video-planner/)
- **开放状态：** 已开源基于 Wan 2.1 I2V 14B 的 Diffusion Forcing + History Guidance 视频规划训练与采样代码，并链接 Hugging Face 演示空间与模型。
- **核对范围：** `main.py`、`experiments/exp_video.py`、`algorithms/wan/{wan_t2v.py,wan_i2v.py}`。
- **通读：** 已完成

## 核心入口与模块

- Hydra + PyTorch Lightning 主入口：`main.py:run_local()` 构造 `VideoPredictionExperiment`（`experiments/exp_video.py`）与 `WanImageToVideo`（`algorithms/wan/wan_i2v.py`，继承 `WanTextToVideo`）：训练阶段由 `training_step()` 执行 `encode_video()` / `encode_text()` / `clip_features()` / `add_training_noise()`（历史与未来帧独立噪声）计算 flow matching 损失；推理/生成计划由 `sample_seq()` 结合 History Guidance 与文本 CFG 迭代去噪并 `decode_video()` 解码出人手视频计划。

## 对 wiki 的映射

- [`wiki/entities/paper-sa-2512-15840-lvp-large-video-planner-enables-generalizable-ro.md`](../../wiki/entities/paper-sa-2512-15840-lvp-large-video-planner-enables-generalizable-ro.md)
