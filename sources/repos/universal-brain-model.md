# facebookresearch/universal-brain

- **类型：** repo
- **维护者：** Meta FAIR
- **代码：** https://github.com/facebookresearch/universal-brain/tree/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed
- **论文：** https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/paper/universal_brain_model.pdf
- **项目页：** https://aidemos.atmeta.com/universal-brain/
- **权重入口：** https://huggingface.co/facebook/universal-brain-base
- **映射：** [知识详情](../../wiki/entities/paper-universal-brain-model.md) · [论文归档](../papers/universal-brain-model.md)

静态核对 `universal_brain/processor.py`、`universal_brain/checkpoints.py` 及 `universal_brain/launch.py`。预处理器依据型号及设备加载配置，输出窗口张量与适用的位置字段；编码器按同一配置读取权重、分批计算 token。Slurm 配置启动与本地载入公开权重是不同入口。未运行代码或模型。仓库代码 MIT，权重单独适用 CC BY-NC 4.0。


## 2026-12-29 发布更新

- 核对 main 固定提交 [57091e4458ab1a97f2507bd05e66a4dfb182b212](https://github.com/facebookresearch/universal-brain/tree/57091e4458ab1a97f2507bd05e66a4dfb182b212) README、LICENSE（MIT）、pyproject（0.1.1 / Python ≥3.12 / neuroai 0.5.0）、processor.py、checkpoints.py、launch.py；报告 [arXiv:2612.34411v1](https://arxiv.org/abs/2612.34411v1)。
- [Base](https://huggingface.co/facebook/universal-brain-base) 等模型卡与公开 API 四个权重均 CC BY-NC 4.0，非 gated。四卡指 61k h；large 入口 401，README 标 coming soon。无权重完整下载或推理。
- 新 README 的 `load_processor("base", device="eeg")` / `load_encoder("base",device="eeg")` 与当前 `resolve` 一致；HF 卡仍列 hf:// 字符串示例，实际 resolver 的外部接口接收尺寸或本地路径，不能据旧示例保证可运行。编码器通过 neuraltrain 加载并按设备切分，位置 fields 由 NeuralSet extractors 处理。
- 预训练 launch 配方通过 Slurm + neuraltrain，与公开 encoder API 不是同一路径；预训练所用多数据源、数据协议及许可分别核对。
