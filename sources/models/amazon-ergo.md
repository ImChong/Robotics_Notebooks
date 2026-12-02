# Amazon Ergo-1.0 模型卡与发布资料 | Amazon Ergo-1.0 Model Card and Release

- **发布方：** Amazon Frontier Model Research，2026-12-01。
- **原文：** [官方发布](https://www.aboutamazon.com/amazon-ergo) · [Amazon-FMR 模型卡（固定版本）](https://huggingface.co/Amazon-FMR/Ergo/blob/368c86648a928e769539f3f720a42aa85450d1eb/README.md) · [Bedrock 模型卡](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html)。
- **模型文件：** [MXFP4](https://huggingface.co/Amazon-FMR/Ergo) · [MXFP8](https://huggingface.co/Amazon-FMR/Ergo-mxfp8) · [BF16](https://huggingface.co/Amazon-FMR/Ergo-bf16)。
- **通读：** 已完成
- **核对范围：** 通读发布方 Hugging Face 模型卡（规格、评测、局限、许可与监管信息），并交叉核对 Amazon 发布文章、[模型配置](https://huggingface.co/Amazon-FMR/Ergo/blob/368c86648a928e769539f3f720a42aa85450d1eb/config.json)及[许可原文](https://huggingface.co/Amazon-FMR/Ergo/blob/368c86648a928e769539f3f720a42aa85450d1eb/LICENSE.md)。未下载全量权重或运行推理。
- **沉淀到 wiki：** [Amazon Ergo](../../wiki/entities/amazon-ergo.md)。

模型卡明确公开的是权重：总参数 1.1T、每 token 激活约 55B，文本模型，上下文 1,048,576 token、单次最大输出 131,072 token。官方 MXFP4、MXFP8、BF16 下载体积分别为 626 GB、1.17 TB、2.22 TB；这不是运行显存预算。模型卡指向官方发布的评测方法说明，并将独立安全报告标作待发布；未找到独立公开技术报告链接。监管页提供训练内容公开摘要，不是训练语料或可复现配方。
