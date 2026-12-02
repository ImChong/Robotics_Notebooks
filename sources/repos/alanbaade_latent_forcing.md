# AlanBaade/LatentForcing

- **作者仓库：** [固定版本 fde8fc4](https://github.com/AlanBaade/LatentForcing/tree/fde8fc40377eaeeea49e6043e01c999b69779a53)。
- **检查点：** [作者发布](https://huggingface.co/AlanBaade/LatentForcing/tree/main)，README 指向 200 epoch 主模型和 AutoGuidance 辅助模型。
- **代码许可：** 根 LICENSE 为 MIT；不据此推定模型权重与训练数据适用同一许可。
- **通读：** 已完成
- **核对范围：** 通读 README，定位并核对 `main_jit.py` 的评测入口、`engine_jit.py` 的样本保存及指标、`denoiser_cot.py` 的噪声初始化、调度与求解器；静态核对，未运行 GPU 评测。
- **知识节点：** [Latent Forcing](../../wiki/entities/paper-latent-forcing.md)。

作者 README 的公开代码 Interval CFG 复跑报告 FID 2.4500，不是会议定稿表 11 的 2.48。README 给出 50,000 张评测样本和 50 个采样步；两者不可混写。
