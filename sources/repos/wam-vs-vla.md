# iPPLab/WAM-vs-VLA 官方发布

- **类型：** repo
- **原文：** https://github.com/iPPLab/WAM-vs-VLA
- **固定提交：** https://github.com/iPPLab/WAM-vs-VLA/tree/119d5cbebf911f9fe488a1d17c1d52aeca0673cf
- **权重：** https://huggingface.co/ipplab/WAM-vs-VLA/tree/1ce709f8d355c90cb42239f129e9b54f7d82e518
- **许可：** MIT 自有代码；FastWAM-JAX MIT、Qwen Transformers adaptation Apache2.0，其他模型数据和模拟器分别遵循其条款。
- **核对日期：** 2026-12-26
- **映射：** [WAM vs VLA](../../wiki/entities/paper-wam-vs-vla-controlled.md)

README、docs/experiments、docs/checkpoints、第三方notice、configs/expert、四项LIBERO配方、Franka protocol及真实源码核查。objective.py 独立抽样tv/ta/nv/na，clean latent首帧，未来误差排除首帧；lambda_action/video加权，without_vct video_loss0仍计算对应路径（非删掉Wan）。mot.build_mot_attention_mask 构造首次帧/未来/动作block，action copies互相隔离；Standard仅首帧KV，Joint可见全视频。models/w_wam.infer_action standard先prefill_video_cache，循环10步Euler；Joint走denoise_joint，需noise_video；Q-VLA action.py bind相同shared ActionBlock、独立参数格式、Qwen原生旋转。两个 inference.py 初始噪声由noise closure构造一次而后复用。compare predict计时要求W-WAM text_cache disabled，输出finite/[32,7]/[32,14]；不是闭环成功。公开Frank配置无真实权重或实际robot deployment、安全控制。

提取实际原始 build_mot_attention_mask / video_self_attention_mask_numpy / normalize_copy_lengths / mix_episodes，NumPy作为jnp.asarray替代，7/7合成CPU合同检查标准/Joint遮挡、copy隔离、2非法长度、嵌套与顺序稳定；未安装JAX/GPU、未跑训练、推理或仿真。46配方含microbatch差异，RoboTwin主模型1024 vs F30/L30积累4×256，随机采样流不同。

HF model card公开非gated，10个仿真BF16政策目录与checkpoints.json一致，实际meta total usedStorage112867338194 bytes；LIBERO W 8,798,016,069 B；Q 13,766,780,335 B；其他四组对应robotwin,rc100,rc200,plus51。W需额外共享VAE与UMT5 ~12.8GB，Q需小processor。权重非全参数+优化器训练checkpoint范围；只发布5×两类Standard/M30，不含Joint/VCT/真机策略及示范，也无真实机器人安全控制。本次核对小manifest/card，未下载模型。
