# Adonis-galaxy/Ego2Wrist 官方仓库

- **仓库：** https://github.com/Adonis-galaxy/Ego2Wrist
- **固定提交：** [`c4731518`](https://github.com/Adonis-galaxy/Ego2Wrist/tree/c47315183de6da8d205b2ba73bb192ac526ff61b)
- **论文 / 项目：** [论文归档](../papers/ego2wrist_arxiv_2611_29850.md) · [项目页归档](../sites/ego2wrist-project.md)
- **代码许可：** Apache-2.0；内置 DWM 子集也为 Apache-2.0。
- **权重许可：** [作者模型卡](https://huggingface.co/adonis126/Ego2Wrist)列出 M0 EMA（主表）与 M0 raw（后续循环初始化）LoRA，各约 753 MB，许可是 **CC BY-NC 4.0**。另需 Wan2.2-Fun-5B-InP；DINOv3、WiLoR 及数据分别核对许可和访问条款。
- **核对日期：** 2026-12-01

## 可检查的运行入口

1. [`e2w.sample`](https://github.com/Adonis-galaxy/Ego2Wrist/blob/c47315183de6da8d205b2ba73bb192ac526ff61b/e2w/sample.py) 是配对测试入口：在 CUDA 上加载 VAE、Transformer 与指定 LoRA，读取测试窗口和缓存文本向量，逐视角编码、`generate` 按固定噪声执行 Euler 步进、解码分视角结果，再对两腕计算指标、写 JSONL 与选定 MP4。这里的真实腕图是评测参照，不是 `real` 条件的生成输入。
2. [`e2w.train`](https://github.com/Adonis-galaxy/Ego2Wrist/blob/c47315183de6da8d205b2ba73bb192ac526ff61b/e2w/train.py) 和 `tools/data/` 提供分阶段训练与配对数据处理；仓库发布划分配置、转换与缓存脚本，但不直接打包四个配对数据集。
3. [`hcc.score_videos`](https://github.com/Adonis-galaxy/Ego2Wrist/blob/c47315183de6da8d205b2ba73bb192ac526ff61b/hcc/score_videos.py) 可对头图与双腕面板打分；手在 13 个抽样帧中可用少于 3 帧时单腕分数为 NaN。野外循环用 `rsi/` 的筛选、标注、生成、评分和重建索引脚本，`rsi/generate.py` 才是只含头图的生成入口。官方配方的筛选与描述依赖 Gemini API；获取 Egocentric-10K 前需接受数据条款。
4. README 推荐 Python 3.10 与显存 48 GB 的 NVIDIA GPU，HCC 与面板模型的 Transformers 版本有差异。WorldWander 对照实现不随本仓提供。此处为固定源码路径核对，未运行 GPU 或访问受限数据。

- [实体：Ego2Wrist](../../wiki/entities/paper-ego2wrist.md)
