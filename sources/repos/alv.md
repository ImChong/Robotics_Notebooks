# ALV：由动作到语言再到视觉的人形全身控制：官方代码

- **类型：** 源码仓库
- **仓库：** <https://github.com/GalaxyGeneralRobotics/ALV>
- **项目页：** <https://galaxygeneralrobotics.github.io/alv/>（[归档](../sites/alv.md)）
- **论文：** <https://arxiv.org/abs/2611.37854>（[归档](../papers/alv_arxiv_2611_37854.md)）
- **核读版本：** [初始公开提交 b0b34b1](https://github.com/GalaxyGeneralRobotics/ALV/tree/b0b34b19facd1275bef50e32c227d5a4751f6c03)（2026-11-30）。
- **核查日期：** 2026-12-01

Apache-2.0；`alv.tokenizer.train.train` 训练 tokenizer，`alv.la.train.launch` 训练语言策略，`generate.py` 离线生成，`realtime.py` 提供 Streamer；`alv.la.codec.worker decode` 是独立可调用解码入口。上游骨干、机器人资产和数据许可须分别核对。README 标注语言阶段的 EMA 步数，但项目页未列其下载入口，GitHub Releases 无发布条目；未实际运行训练或机器人。

## 已核对的源码入口

| 环节 | 公开实现与所需资产 |
|---|---|
| 流式生成 | README 的 Streamer 示例调用 `alv.la.checkpoint.load_policy`，再由 `alv.la.realtime.Streamer.request` 保留已承诺前缀并调用 `alv.la.generate.sample_window`；此入口返回动作码，不发送关节命令。 |
| 离线生成与解码 | `python -m alv.la.generate` 用本地策略检查点生成动作码，`NativeDecoder` 调用 `alv.la.codec.worker decode`。需另备 tokenizer 检查点、码本、归一化统计及匹配的机器人 XML；公开 Qwen3-VL 主干不能替代这些资产。 |
