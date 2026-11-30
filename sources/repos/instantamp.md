# InstantAMP：官方源码与复现说明

- **类型：** repo
- **链接：** <https://github.com/RoboticsResearchHubVN/InstantAMP>
- **核对版本：** [9fc8031](https://github.com/RoboticsResearchHubVN/InstantAMP/tree/9fc8031055a18d58e84d9de90639660e7aa6b491)
- **核对范围：** 完整官方 README；源码核对训练与评估入口、世界模型与 PPO 梯度组合、动作数据转换、依赖与许可。未下载训练数据，未运行 GPU 训练或真机。
- **通读：** 已完成
- **许可证：** 项目 MIT；G1 模型和外部动捕依其各自许可，不随 MIT 转授。
- **入库日期：** 2026-11-30
- **知识节点：** [InstantAMP](../../wiki/entities/instantamp.md)

## 一手材料索引

- [作者报告与实验口径](https://github.com/RoboticsResearchHubVN/InstantAMP/blob/9fc8031055a18d58e84d9de90639660e7aa6b491/README.md#results)：默认 4096 环境单种子计时表与 8192 环境 60 分钟图表分别报告。
- [训练](https://github.com/RoboticsResearchHubVN/InstantAMP/blob/9fc8031055a18d58e84d9de90639660e7aa6b491/instantamp/train.py)、[评估](https://github.com/RoboticsResearchHubVN/InstantAMP/blob/9fc8031055a18d58e84d9de90639660e7aa6b491/instantamp/evaluate.py)、[第三方许可](https://github.com/RoboticsResearchHubVN/InstantAMP/blob/9fc8031055a18d58e84d9de90639660e7aa6b491/THIRD_PARTY_NOTICES.md)。
- 动作从 [legged_lab](https://github.com/zitongbai/legged_lab) 和 [Unitree LAFAN1 重定向](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) 获取；后者涉及非商用许可。
