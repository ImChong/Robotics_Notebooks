# facebookresearch/universal-brain

- **类型：** repo
- **维护者：** Meta FAIR
- **代码：** https://github.com/facebookresearch/universal-brain/tree/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed
- **论文：** https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/paper/universal_brain_model.pdf
- **项目页：** https://aidemos.atmeta.com/universal-brain/
- **权重入口：** https://huggingface.co/facebook/universal-brain-base
- **映射：** [知识详情](../../wiki/entities/paper-universal-brain-model.md) · [论文归档](../papers/universal-brain-model.md)

静态核对 `universal_brain/processor.py`、`universal_brain/checkpoints.py` 及 `universal_brain/launch.py`。预处理器依据型号及设备加载配置，输出窗口张量与适用的位置字段；编码器按同一配置读取权重、分批计算 token。Slurm 配置启动与本地载入公开权重是不同入口。未运行代码或模型。仓库代码 MIT，权重单独适用 CC BY-NC 4.0。
