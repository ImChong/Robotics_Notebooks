# Alchemy3D 官方代码、权重与数据开放边界

- **代码：** [libd1/Alchemy3D 固定提交 e97f784dcca788fe516680197906bd7153038bb5](https://github.com/libd1/Alchemy3D/tree/e97f784dcca788fe516680197906bd7153038bb5) Apache-2.0；O-Voxel MIT 与第三方条款另计。
- **论文：** [arXiv v1](../papers/alchemy3d-arxiv-2609-34271.md) · [官网](../sites/alchemy3d.md)
- **核对日期：** 2026-12-24
- **核对范围：** 固定提交文件树、README/LICENSE/setup.sh、三个 example、norm_scale、Pipeline 基类及图像/文本/分割入口、模型 flow 模块、sampler、mask/color2label 及导出路径；97 Python 文件下载 AST 解析成功。HF 模型与数据卡及实际公开清单，未下载权重及全数据、未执行 CUDA 推理。
- **通读：** 已完成

## 源码运行边界

- `example.py` 调用 Pipeline.from_pretrained，再 cuda、run(source GLB,image)、导出 mesh2glb_fast；`base.py` 根据 pipeline.json 名称动态派发；图像 Pipeline.run 默认 resolution 512，seed42，源 mesh 编码，mask 若给定按源与 mask 联合归一化的 grid，随后 sample_sparse_structure（resolution//16）、sample_shape_slat、sample_tex_slat、decode_latent 得带 PBR 属性网格；comparison_video 可选、GLB 后处理另调用，不能把论文采样计时当全链路耗时。mask 为可选显式约束，不意味着一般模型精确不改无关像素或顶点。Segment.run 跳过 sparse structure，只编码原 shape，再生成 texture SLat，并可 color2label 用 RGB 聚类+映射到源 mesh，保留几何路径而非预测关节。
- [主模型](https://huggingface.co/libadi/Alchemy3D) 固定 revision 45e5e4f4d052c39813d49abfd9fd41d8c5f01177，3阶段 denoiser .safetensors/pipeline.json 可访问。 [Turbo](https://huggingface.co/libadi/Alchemy3D-Turbo) revision 856ccad4dd081ac85e462cd206740fa312c77867，3阶段 LoRA 并依赖主模型；[Instruct](https://huggingface.co/libadi/Alchemy3D-Instruct) a84a84b9d03fe0ea3dd57f62ffc456673d4b7234，3 denoiser及条件投影；[Segment](https://huggingface.co/libadi/Alchemy3D-Segment) 7f000bd7e0f980bdc189f3b000053b8c9193bd07，tex LoRA。三个变体 README 404 但 API 清单存在 checkpoint。论文 Flux 变体 HF 401，未证实公开权重。主模型依赖 Microsoft TRELLIS/TRELLIS.2 编解码器。README Linux/NVIDIA，24GB VRAM 实用下限、验证 H200，不保证 RTX3070 8GB。
- [Alchemy3D-1M HF](https://huggingface.co/datasets/libadi/Alchemy3D-1M) revision c687b205c33f45e0a385e5f46dd3055abda5d99d：150 文件清单包括 CSV 和512 shape/PBR zip；卡明确 HF 受存储限额，ModelScope [对应数据](https://www.modelscope.cn/datasets/libd55/Alchemy3D-1M) 才宣称含 GLB 与1024潜变量全量，未下载确认全部 shard。卡 Apache-2.0，原始资产与下游第三方许可仍须复核。
- [GEdit3D-Bench](https://huggingface.co/datasets/libadi/GEdit3D-Bench) revision da7f4bcc2729794d229c7f24817c2c11e99c98cf：4,836 文件清单，源 GLB、图像及 metadata CSV；全2,100 对，metadata_small 420；论文用400人/MLLM抽样，不直接等同。README 训练代码、自动分割图生成流水线及评测代码均未勾选；评测仓 [edit3dstudio](https://github.com/libd1/edit3dstudio) HEAD 45758f20b62d24b9559fed5d192e3e34031bd940 固定提交文件树仅 LICENSE，无可运行基准实现。
