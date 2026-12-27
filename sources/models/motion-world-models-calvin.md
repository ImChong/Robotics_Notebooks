# MWMs-CALVIN 官方模型发布

- **模型：** https://huggingface.co/variante/MWMs-CALVIN
- **版本：** [dd57ec0208aee58217071b8f445a9a25801800e7](https://huggingface.co/variante/MWMs-CALVIN/tree/dd57ec0208aee58217071b8f445a9a25801800e7)
- **论文：** https://arxiv.org/abs/2612.41448v1
- **项目主页：** https://lostxine.github.io/MWMs/
- **代码：** https://github.com/LostXine/MWMs
- **核对日期：** 2026-12-27
- **核对范围：** 完整模型卡、公开 API 权重文件清单与版本。未下载权重。
- **通读：** 已完成

| 文件 | 作者公布大小与用途 |
| --- | --- |
| `motion_dreamer_calvin_lora.safetensors` | 约 161 MB，stage1 rank-32 adapter，64k |
| `mwms_calvin.safetensors` | 约 523 MB，rank-32 adapter 及头，EMA 8,000 steps，A5000 4.625 |
| `mwms_plus_calvin.safetensors` | 约 846 MB，rank-64 adapter、四 Fourier bands 状态编码及头，EMA 16,000 steps，A5000 4.743/5090 4.721 |

非 gated、非 private；MIT 模型卡声明，另依赖 Apache-2.0 [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) 完整基座（DiT、VAE、文本编码器及 tokenizer）；adapter 文件大小不等于推理显存。官方要求 `--legacy_calvin_normalization` 与历史训练一致（先 BF16 再缩放），新默认相反。仅 CALVIN 发布，不据此声称真机 checkpoint 已开放。

- [论文](../papers/motion-world-models-arxiv-2612-41448.md) · [仓库](../repos/motion-world-models.md) · [实体](../../wiki/entities/paper-motion-world-models.md)
