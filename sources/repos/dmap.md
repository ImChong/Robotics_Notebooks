# DMap / dsolve 官方源码与权重

- **仓库：** [cvg/dmap](https://github.com/cvg/dmap)；固定提交 [0892180871eaa7649a23ee60dcfd4cb47fda86af](https://github.com/cvg/dmap/tree/0892180871eaa7649a23ee60dcfd4cb47fda86af)。
- **许可证：** Apache-2.0（DMap/dsolve代码）；三种 matcher 与各非商业骨干许可证相同，RoMa-Ω MIT，cuDSS 另有条款。未获得训练代码，官方 docs/extend.md 明确尚未发布；不冒称完整训练可复现。
- **核对范围：** 2027-01-02 获取固定版本源码的 src、dsolve、docs、benchmarks、examples，核对 README、安装、端到端数据流、自己的图片/视频、扩展、第三方组件清单、评测 README/config、核心 CLI/匹配/BA/深度/权重/指标入口。未逐个运行 GPU 内核或 dsolve 全套测试，所需 torch、Triton、pycolmap 未安装。
- **通读：** 已完成
- **实际入口：** pyproject.toml 声明 dmap.cli:main → dmap.pipeline.reconstruct.command/reconstruct → scene.run_front_end → matcher 的 view_caches/decode → dense.front_end_inputs → register → dense.dense_ba/dsolve → write_model/write_depths；CLI 输出 COLMAP、深度、位姿、配置与点云。默认 GNC、12目标/视图与环一致过滤，论文 ETH3D benchmark 8目标/视图、Cauchy 2px/20轮、cycle filter禁用，另有 HR 第二次细化。公开 CLI write_fused_cloud 等权固定 gate；论文后续置信加权融合另见深度 stage，不能把 CLI PLY 当表9原实验。
- **权重：** [ETH-CVG/dmap 固定 revision 572f05a7f21c199fe65536573caea706eaa1dcab](https://huggingface.co/ETH-CVG/dmap/tree/572f05a7f21c199fe65536573caea706eaa1dcab)。HF API 元数据三文件字节数/LFS SHA-256与 `src/dmap/matcher/weights.py` 固定清单匹配；没有下载并重算文件 SHA。权重仅 adaptor/head，总569,297,931 B。这不是完整模型体积；VGGT-Ω + 对应 matcher + RoMa-Ω 登记5,281,840,723 B，总运行显存更多；LoopMap/VGGT需获取授权，Pi4 ungated 非商业。
- **本地检查：** 执行原始 weights.py list 成功列7项；用 AST 独立抽取原始 eval/metrics.py 的 rotation_angle_deg / vector_angle_deg / pose_auc_trapz，NumPy验证单位旋转、0.01°、直角、零向量、反向向量、有失败的AUC、空输入七项。没有安装运行 GPU 引擎，未进行真实图像重建。
- **论文：** [原文归档](../papers/dmap_arxiv_2612_35478.md)；[项目](../sites/dmap.md)。
- **对 wiki 的映射：** [DMap](../../wiki/entities/paper-dmap.md)。
