# MDA 官方代码

- **类型：** repo
- **代码：** https://github.com/biansy000/MDA
- **提交：** `69334f6551584c2765e6e5c58d1fdb3c4fe42ca3`，2026-12-24 04:00 UTC，tree 414 项
- **许可证：** Apache-2.0（代码及 HF 模型卡；第三方依赖及数据单独核对）
- **权重：** https://huggingface.co/sy000/MDA，HF revision `e0161c6397ea24f0c35f5f2271b74ff8761d86e3`，非 gated；可见三个 .ckpt，README 总约15GB，推荐 normalL 约5.4GB（未下载）。
- **项目：** https://biansy000.github.io/mda-site/
- **论文：** https://arxiv.org/abs/2606.02552
- **核对范围：** README 全文、demo.py 的 run_inference、model_choice.py、DA3Wrapper inference 路径、DualDPTMogSky head、mog_inference.py 全部 mode/likelihood、train.py 入口、losses.py Mixture/Sky NLL、DA3 YAML；CPU 环境缺 torch，未执行模型、训练、GPU或下载 checkpoint。未读取所有 414 项文件。
- **映射：** [MDA](../../wiki/entities/paper-mda-depth-ambiguity.md)、[论文](../papers/mda_arxiv_2606_02552.md)、[项目](../sites/mda-depth-ambiguity.md)

## 真正的运行入口
- `demo.py` folder/image/video，视频 ffmpeg 解帧，prepare_views → choose_model → load_state_dict(strict=False，打印 missing/unexpected；.ckpt 走 torch.load weights_only=False，仅信任原作者文件) → chunked wrapper.inference → merge/save depth、RGB、camera C2W/intrinsics、sky mask → 可选 viser viewer。默认 mda_mog_sky_normal；主文 checkpoint `--model_name mda_mog_sky_l2`，另 `vggt_mog_l2`，不同 checkpoint 不混写。
- `DualDPTMogSky._forward_impl` 融合多尺度 feature，depth/confidence/weight，每头独立；finite-only log_softmax、full log_softmax、sky argmax。DA3Wrapper 分块调用 `find_gmm_mode_gpu_chunk`，可通过 mask 填 sky，输出深度与相机。 `_prepare_inputs` 只读 batch0。
- `mog_inference.py` 的 `find_gmm_mode_gpu` 普通 logl2 默认 candidate means + confidence-weighted pairwise midpoints，再强 Wolfe LBFGS，每像素跟踪最低 NLL；`noopt` 才 score means，`onlyp` 仅 mixture weight。fast path `MDA_ACCEL=1` / FAST_DECODE score means+midpoints 一次，不做 LBFGS；不等同论文 §3.3 仅 component mean。README L40S 加速1.6–4.7×，dolomiti 16帧深度平均差0.15%，部分 benchmark 各指标差1%内，非严格相等，也非全量复现。加速还含 BF16 backbone/cache/融合卷积/可选第三方kernel。
- `find_gmm_mode_gpu_multilayer` 实际 primary mode + last expert，transparent mask sum>N/2（K2 即 >1），与论文 B.5 sum>1.5 且第一/最后 head 的表述不同；当前三个 HF checkpoint 无单独透明模型。不得把代码 demo 当成论文所有变体复现。
- `src/training/train.py experiment=mda/da3_mog_sky_full` Hydra instantiate data_module/model/trainer，trainer.fit；YAML train criterion logl2 + clamp_logp，lr3e-5、max_epochs10、accumulate2。实际代码 get_nll 在 log-depth 做 -logsumexp，含 clipping/regularizer、quantile .98 和 sky 分类项。与论文11k/1e-4/batch48存在参数差异，训练数据 YAML 含 Spring，未见 MvsSynth。公开 eval scripts 分 multi-view / video-depth 两轨。
