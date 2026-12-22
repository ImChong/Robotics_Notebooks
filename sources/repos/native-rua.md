# Native-RUA 官方实现

- **类型：** repo
- **代码：** https://github.com/WZDTHU/NativeRUA
- **权重：** https://huggingface.co/Good-Fellow/NativeRUA-9B-RoboDojo
- **核对日期：** 2026-12-22
- **核对范围：** 固定提交 f312c495556b435a68de48949a8e689631d53d8e，通读 README、架构文档、脚本指南，以及 harness/episode.py、core/agent/loop.py 中的运行通路；模型/数据入口来自仓库发布表，未下载权重或运行真机。
- **通读：** 已完成

评测脚本将任务配置传至 nativerua.harness.run；HarnessEpisode 包装模型循环和持久 Python worker。AgentLoop 逐次消费模型回复和工具回执，并应用轮次与时间预算。RoboDojo 的 pure RGB 适配器是独立通路；物理工作站须另按其适配器与标定部署。

- [论文归档](../../sources/papers/native-rua-arxiv-2612-28879.md)
- [详情节点](../../wiki/entities/paper-native-rua.md)
