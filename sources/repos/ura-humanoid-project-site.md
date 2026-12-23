# URA 项目展示站点源码

- **仓库：** [ura-humanoid/ura-humanoid.github.io](https://github.com/ura-humanoid/ura-humanoid.github.io)
- **核查版本：** [82fa937629ca12827af6e7faed517c5213bf1611](https://github.com/ura-humanoid/ura-humanoid.github.io/tree/82fa937629ca12827af6e7faed517c5213bf1611)，核查于 2026-12-23。
- **配套资料：** [官方项目页归档](../sites/ura-humanoid.md) · [论文归档](../papers/ura-humanoid-arxiv-2612-29055.md)
- **实现边界：** README 将此仓库定义为静态项目页。入口为 `index.html` 和 `lab.html`，包含展示脚本、视频和图表资源。核查提交的文件树与公开 Releases 后，未发现 WAV 训练、校准、控制部署入口或检查点。仓库未声明项目级许可。
- **数据边界：** `assets/data/bodies61.json` 是 61 机体的图表条目，`curves.json` 是 G1 后空翻与 Fourier N1 慢跑的曲线数据，`wm_err.json` 是校准前后预测误差汇总，另有公开演示媒体。预训练用的内部重定向运动数据和真机逐帧传感器、指令与动捕日志未在此仓库发布。

## 对 wiki 的映射

- [URA 论文实体](../../wiki/entities/paper-ura-humanoid.md)
