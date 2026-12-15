# Tencent Hy4 正式版权重及微调实现

- **类型：** 官方实现、技术说明及模型发布。
- **固定版本：** [Tencent-Hunyuan/Hy4@9d7fb8677529acef64e6dd6a7332ad077f6b126c](https://github.com/Tencent-Hunyuan/Hy4/tree/9d7fb8677529acef64e6dd6a7332ad077f6b126c)。
- **权重：** [Hy4](https://huggingface.co/tencent/Hy4)、[Hy4-FP8](https://huggingface.co/tencent/Hy4-FP8)、[Hy4-base](https://huggingface.co/tencent/Hy4-base)。
- **发布范围：** 公开权重、推理集成说明、DeepSpeed/LLaMA Factory/ms-swift 微调示例以及技术规格。大规模预训练数据和端到端预训练管线不属于这个发布仓。
- **许可：** 仓库 `LICENSE` 为 Tencent Hy License 1.0。
- **核对范围：** 官方 README 与模型卡，`finetune/README.md`、`finetune/deepspeed_support/train_vl.sh`、`train_vl.py` 与示例数据。读取正式版发布规格、模型种类、视觉输入与草稿器、微调/推理接口和评测声明。
- **通读：** 已完成
- **技术边界：** 该仓未实现外部推理引擎内部算子。独立安全系统卡另行发布；该 PDF 不作为此处的训练、模型结构或效果证据。
