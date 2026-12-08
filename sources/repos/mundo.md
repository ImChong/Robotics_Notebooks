# Luo-Yihang/Mundo

- **仓库：** <https://github.com/Luo-Yihang/Mundo>
- **固定版本：** [cacb2cf80852c64b07b016e79b4f1d87abf7e057](https://github.com/Luo-Yihang/Mundo/tree/cacb2cf80852c64b07b016e79b4f1d87abf7e057)
- **发布状态：** README 记载 2026-11-30 发布推理代码与权重。源码仓库标注 Apache-2.0；不是全套训练代码或训练集的发布声明。
- **权重：** [固定 HF revision](https://huggingface.co/Luo-Yihang/Mundo/tree/cca93526cec394aac8270d16aaa6b15ed058acf5) 非 gated，模型卡标注 Apache-2.0，提供 `mundo_lora.safetensors`，不是完整 MiniMax-H3。上游模型依各自许可。
- **核对日期：** 2026-12-08。
- **核对范围：** README、配置、`mundo.cli`、重建阶段和 `render.pipeline` / `sampler`；默认 8 卡、32 步，权重须先合并与切分。运行了 `python -m mundo --help`，未下载权重、调用重建 Agent 或执行 GPU 推理。
- **映射：** [Mundo 主实体](../../wiki/entities/mundo-world-model.md) · [论文 v1](../papers/mundo_arxiv_2611_37932.md)
