# MobileRUA Dataset：公开仿真评测轨迹

- **原始发布：** [Hugging Face 数据卡](https://huggingface.co/datasets/MobileRUA/MobileRUA-Dataset)
- **数据版本：** [4ab862d](https://huggingface.co/datasets/MobileRUA/MobileRUA-Dataset/tree/4ab862d5b90f06f821ff57b578e64eb505ae02ea)
- **许可：** 发布者自有内容为 MIT；不含上游加密场景、BEHAVIOR 密钥、Isaac Sim 或 RobotAgentBench 场景二进制；已再分发的 R1 Pro 资产另见许可说明。
- **核对范围：** 数据卡、公开 API 元数据和两个 CSV 评测索引；未下载整套视频、大体积轨迹或资产包。
- **通读：** 已完成

| 配置 | 发布粒度 | 索引复算 |
| --- | --- | --- |
| behavior1k | test 100 行、T00–T99 各一回合；附五视角视频与轨迹 | 42 个 native_success，平均 Q-score 0.548544 |
| robotagentbench | test 100 行、37 个任务；附四视角回放与轨迹 | 逐任务平均、按五能力维度等权汇总为 70.4868 |

200 行是两个仿真评测索引的合计，不是 200 个训练示范，也不代表全量帧数或动作步数。发布者移除了私有运行元数据与原始 RPC 流，请勿用公开归档推断完整线上供应端时序。
