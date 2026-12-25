# BrainToken 0.1.0 官方推理库

- **GitHub：** <https://github.com/BAAI-Brain-Inspired-Group/braintoken>
- **项目页：** <https://brainmu.com/braintoken>
- **模型集合：** <https://huggingface.co/collections/baai-brain/braintoken-1221>
- **机构：** 北京智源人工智能研究院（BAAI）
- **版本：** v0.1.0，固定提交 [15ef1c0](https://github.com/BAAI-Brain-Inspired-Group/braintoken/tree/15ef1c0cf94aa8a93de961e83c1c5b062464b91ae78b8fb6d775b8357d7b6be0)
- **通读：** 已完成
- **核对范围：** 官方 README、docs/inputs.md、docs/usage.md、examples/README.md、examples/data/README.md、pyproject.toml、CITATION.cff 与 LICENSE；Git 树 93 项，四个模型的输入配置、数据转换与归档脚本，核心 loading.py、registry.py、api.py、preprocess.py、_resampling.py、_normalization.py、classification.py、selftest.py 与 _model 下网络、注意力、卷积、体数据和量化实现。实际检查 24 个 Python 文件 AST 与固定 blob 一致；未执行模型权重推理、未逐项执行 notebook 或下载完整数据。
- **核验日期：** 2026-12-25

## 可执行路径

Python >=3.10、PyTorch >=2.4，NumPy/SciPy、Safetensors 与 HF Hub 依赖；安装包为 braintoken 0.1.0。默认 CPU，device="auto" 才自动选 CUDA；加载指定单个模型的 config.json 与 model.safetensors，核验完整配置及 SHA-256 后再在 meta device 构造结构并严格载入 FP32 EMA 参数。禁止将跨检查点的 index 当作相同语义。

Tokenizer.prepare 分别处理时序网格、体记录和单变量行为序列。保留采集顺序、样本观测掩码、时间轴和重建所需尺度偏置；连续信号降采样前抗混叠，计数重分箱守恒而非插值上采样。encode 将固定输入 canvas 卷积投影到 patch 网格；patch_mask 仅保留至少有一个观察值的 patch，以 row-major 位置进入共享 24 层编码 Transformer，64 维向量以八个独立余弦最近邻 codebook 量化，得到 [N,8] 离散 ID。from_ids 要求检查点摘要一致及 mask 形状和 token 数一致。decoder_features 返回 [N,1024]；decode 按网格散布特征再走卷积头，可用 tiled=True 对解码尾部带重叠地分块降低内存。

examples/roundtrip.py 生成 .npz（int16 ids、token_mask、sample mask、scale、offset、rows、units、rate、timestamps 等），重载后恢复观测区物理量；体数据是标准化 BOLD，不直接 to_physical。classification.py 单独训练下游双向 GRU 分类头，要求同输入类型、固定行序、完整 patch 网格且仅支持时序；不是 BrainMU 模型训练脚本。未发现 tokenizer 预训练或 BrainMU 1.0 foundation model 训练代码。

## 本地有限验证

对固定 24 个核心/示例 Python 文件 AST 解析并核对 Git blob 全部通过。未安装 PyTorch/Safetensors/HF Hub，未运行 selftest 或模型 forward；使用隔离的原版 registry/preprocess 模块（绕过包顶层模型依赖）实测 16 输入定义和 178 行为变量；64×1328、160 Hz 合成 EEG 加一个全缺失 8×8 patch，固定 canvas (1,256,3840)，有效 token patch 1327，行为 80 点的 canvas (1,1,7680) 与 mask 80，均通过。此为数据接口验证而非神经解码效果。

示例录音独立许可：PhysioNet EEG 为 ODC-BY 1.0；猕猴抓取适配切片 CC BY-SA 4.0；Allen 小鼠 DANDI CC BY 4.0；人脑 fMRI、MEG、fNIRS 的三个 OpenNeuro 样例 CC0。源码与模型 Apache 2.0 不会覆盖数据原许可。八个 .npz 随库提供，数据重建脚本另需约 1.9 GB 来源下载。
