# BriLL: Bridging the Perception Gap in LiDAR Height Maps for Humanoid Locomotion

- **原文：** [arXiv v1](https://arxiv.org/abs/2612.16671v1) · [PDF](https://arxiv.org/pdf/2612.16671v1) · [HTML](https://arxiv.org/html/2612.16671v1) · [作者资料](https://youtu.be/Fq-KC2Ob_04)
- **通读：** 已完成
- **范围：** arXiv v1 正文与相关实验附录，重点核对仿真地形消融、图 5、实机验证。
- **作者/维护方：** Yiwen Wang、Sicen Li、Xikun Liu 等（浙江大学、云深处科技等）。

## 核对记录

- 方法：对局部地图减均值以去整体高程偏移，与本体感知历史编码；仿真训练用干净图重建作为辅助任务。机载侧做多帧融合、踏面结构补全与高频位姿对齐。
- 实验或发布证据：作者对五种地形分别报告仿真通过率和速度 RMSE；特别指出直接用重建图会在离散障碍和缝隙上退化。全尺寸人形完成多类零样本实机演示，包括积水和夜间。
- 边界：去均值不能修复局部几何误差或航向漂移。补充视频为示范，未核实公开训练或部署代码。
