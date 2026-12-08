# FreeTacMan

- **类型：** 论文原文
- **arXiv 与版本：** <https://arxiv.org/abs/2506.01941v4>
- **PDF：** <https://arxiv.org/pdf/2506.01941v4>

- **通读：** 已完成
- **核对范围：** 通读 arXiv:2506.01941v4 PDF 正文 §§I–V、表 I–IV、附录 I–V，含坐标标定、训练超参与 12 人设备对照。

## 原文核对

- 表 II 中 5 项真机任务每项 20 次，视觉 ACT、直接加触觉、加触觉预训练的平均成功率分别为 21%、55%、71%。预训练组插 USB 仅 20%，作者讨论了逆运动学精度与接触建模的限制。采集用户实验使用 CPUT 等指标，须与策略成功率分开。
- 可穿戴双指设备同步获取视觉触觉，标记点轨迹经手眼和末端位姿变换转为机器人关节轨迹。论文将预训练与下游策略训练分开。
- 对应条目：[FreeTacMan](../../wiki/entities/paper-sa-2506-01941-freetacman-robot-free-visuo-tactile-data-collect.md)
- 官方项目页核查：[sa-2506-01941-freetacman-robot-free-visuo-tactile-data-collect-project](../sites/sa-2506-01941-freetacman-robot-free-visuo-tactile-data-collect-project.md)。
- 源码运行入口：[opendrivelab-freetacman](../repos/opendrivelab-freetacman.md)。
