# OpenLAM 公开策略权重

- **链接：** https://huggingface.co/primotion-ai/OpenLAM/tree/a62822f7d5ac8c1b0adf5047417f3b2463a8d606
- **核对：** 模型卡、API文件列表175项、index.csv 28条真实机器人策略（YAM18、Piper5、Wuji5），策略索引总字节450,495,170,889；全仓608,741,033,693字节，另含LIBERO、RoboTwin、VLABench、DexJoCo-X四类仿真策略。
- **通读：** 已完成

未见 OpenLAM-14B-encoder、各LAM训练权重或Wan-base adapter 目录；README指导未发布teacher使用自己的可信导出，不应认为完整教师已发布。实际policy index包含部分任务的baseline/lam与部分消融、不涵盖所有报告权重；需要按索引固定revision与哈希、配置和归一化配套。非门控不等于有项目级许可。仅核对索引与元数据，未下载大文件。

[知识页](../../wiki/entities/paper-openlam.md)
