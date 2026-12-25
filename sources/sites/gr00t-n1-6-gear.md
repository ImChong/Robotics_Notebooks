# GR00T N1.6 — GEAR 技术发布与公开模型卡
- **来源：** <https://research.nvidia.com/labs/gear/gr00t-n1_6/>
- **模型卡：** <https://huggingface.co/nvidia/GR00T-N1.6-3B>
- **日期：** 2025-12-15；2026-12-25 复核
- **通读：** 已完成
- **核对范围：** 官方项目页正文、结构与数据混合图，下载页面加载的 JS 图表数据并核对全部 15 个任务；HF README、模型配置、processor_config、LICENSE；未发现独立 N1.6 arXiv；未获取内部完整训练集，未运行实验。
- **关键事实：** 32 层 DiT 取代 16 层；VLM 支持 native aspect ratio、预训练顶四层解冻；多数本体用相对动作。官方公布新增数千小时数据，300k 预训练更新，batch 16384；后训练 10k–30k、batch 至多 1024。任务图表见 [版本实体](../../wiki/entities/paper-gr00t-n1-6.md)，每任务试次数未见披露。
- **边界：** N1.6 base HF revision `d0814e7ecb19202e7c8468b46098b0b7ef3a6d61`；卡中泛化能力及联合世界建模描述不提供对应完整训练配方。权重非商用；项目页并非正式论文。
