# VR4WAM 官方权重 / Official Checkpoints

- **模型卡：** <https://huggingface.co/Robbyant-Research/VR4WAM>
- **固定发布：** [144296f49ebb773f76d68961c6c6be46f2f4f121](https://huggingface.co/Robbyant-Research/VR4WAM/tree/144296f49ebb773f76d68961c6c6be46f2f4f121)
- **核对范围：** 模型卡和公开 API 文件清单；未下载大权重、未运行评测。
- **通读：** 已完成
- **许可证：** 模型卡标注 MIT，模型发布未设访问申请；外部编码器和数据集各自保留条款。
- **映射：** [论文详情](../../wiki/entities/paper-vr4wam.md) · [论文归档](../papers/vr4wam.md)。

发布清单实有 15 个策略权重：500k 步的 3 个预训练权重，以及 LIBERO、RoboTwin、RoboCasa、RoboDojo 各 3 个微调权重。三个变体分别是 Wan VAE、V-JEPA 2.1 和 Feature Forcing 耦合版。另有独立的 PCA 接口、配置索引、校验和；12 个微调目录均配归一化统计。冻结编码器本体和报告中的两套真机任务专用权重不在该发布清单中。
