# ALV：由动作到语言再到视觉的人形全身控制：官方代码

- **类型：** 源码仓库
- **仓库：** <https://github.com/GalaxyGeneralRobotics/ALV>
- **项目页：** <https://galaxygeneralrobotics.github.io/alv/>（[归档](../sites/alv.md)）
- **论文：** <https://arxiv.org/abs/2611.37854>（[归档](../papers/alv_arxiv_2611_37854.md)）
- **核查日期：** 2026-12-01

Apache-2.0；`alv.tokenizer.train.train` 训练 tokenizer，`alv.la.train.launch` 训练语言策略，`generate.py` 离线生成，`realtime.py` 提供 Streamer；`alv.la.codec.worker decode` 是独立可调用解码入口。上游骨干、机器人资产和数据许可须分别核对。README 标注语言阶段的 EMA 步数，但项目页未列其下载入口，GitHub Releases 无发布条目；未实际运行训练或机器人。
