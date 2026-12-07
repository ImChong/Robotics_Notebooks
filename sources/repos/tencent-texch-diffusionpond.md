# Tencent-TEXCH/DiffusionPOND 官方代码与权重

- **固定代码版：** [d642f14](https://github.com/Tencent-TEXCH/DiffusionPOND/tree/d642f14d4477bfd5932b7709262ac1b7b0c94e6a)，仓库根目录 Apache-2.0；基础模型及第三方依赖各有许可。
- **源码入口：** [visual_rl/train.py](https://github.com/Tencent-TEXCH/DiffusionPOND/blob/d642f14d4477bfd5932b7709262ac1b7b0c94e6a/src/visual_rl/train.py)，由命令行选配置进入 POND runner；[loop.py](https://github.com/Tencent-TEXCH/DiffusionPOND/blob/d642f14d4477bfd5932b7709262ac1b7b0c94e6a/src/visual_rl/training/pond/loop.py) 区分候选采样、critic 更新、生成器更新和 EMA 参考。
- **模型卡：** [Hugging Face 固定版本](https://huggingface.co/Tencent-TEXCH/DiffusionPOND/tree/12f1bbfb462e3dacc932dbecdc06fbba848d3fc5) 为公开 LoRA 适配器，含 SD3.5 图像四组、Wan2.1 1.3B rCM 1000-step 与 14B rCM 700-step 两组；不包含完整基础权重，也未看到 H3 或自回归实验权重。
- **验证范围：** 2026-12-07 核对公开代码、配置、模型文件清单；未下载权重、未执行训练或推理。
