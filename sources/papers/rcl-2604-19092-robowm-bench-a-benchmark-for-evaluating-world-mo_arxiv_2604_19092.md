# RoboWM-Bench

- **类型：** 论文原文
- **arXiv 与版本：** <https://arxiv.org/abs/2604.19092v2>
- **PDF：** <https://arxiv.org/pdf/2604.19092v2>

- **通读：** 已完成
- **核对范围：** 通读 arXiv:2604.19092v2 正文第 1–5 节、表 1–12 与附录 A–J

## 原文核对

- 表 2 的真实视频回放中，人手重定向平均 97.1%，仿真预训练后再用真实轨迹适配的 IDM 为 95.7%，仅用真实轨迹为 71.4%。手部接触边界会影响回放结果，附录 F 对比后未使用估计深度。
- 人手生成视频经重定向转换，机器人视频通过逆动力学估计动作，两条分支最终在重建仿真中统一做执行验证。
- 对应条目：[RoboWM-Bench](../../wiki/entities/paper-rcl-2604-19092-robowm-bench-a-benchmark-for-evaluating-world-mo.md)
- 官方项目页核查：[rcl-2604-19092-robowm-bench-a-benchmark-for-evaluating-world-mo-project](../sites/rcl-2604-19092-robowm-bench-a-benchmark-for-evaluating-world-mo-project.md)。
- 源码运行入口：[fffstrong-robowm-bench](../repos/fffstrong-robowm-bench.md)。
