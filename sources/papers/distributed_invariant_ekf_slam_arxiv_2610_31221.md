# Distributed Invariant EKF SLAM（arXiv:2610.31221）

> 来源归档（paper）

- **标题：** Consistent Distributed Invariant EKF SLAM with Point and Object Features
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.31221>
- **PDF：** <https://arxiv.org/pdf/2610.31221>
- **代码：** <https://anonymous.4open.science/r/Joint-CI-for-Distributed-RI-EKF-SLAM-E14B/>
- **入库日期：** 2026-10-29
- **线索来源：** [机器人缺的，是更多示范，还是更多成功解法？｜附代码与项目入口](../blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md)（具身智能小站，2026-10-29）
- **一句话说明：** Joint-CI在接收机器人的误差坐标中构造位姿与公共特征联合估计，再做部分状态协方差交集；仿真及真实数据派生实验检验精度与不确定性一致性。

## 开源状态

- **项目页未列 GitHub**（步骤 2.5 核查，2026-10-29）：公众号给出的是 anonymous.4open.science 匿名链接，无法核查为完整公开仓库。

## 历史摘录（原二手线索，原文核对见下）

- 多机器人共享地图时保留估计一致性。
- Joint-CI在接收机器人的误差坐标中构造位姿与公共特征联合估计，再做部分状态协方差交集；仿真及真实数据派生实验检验精度与不确定性一致性。
- 指标：公众号未给具体数字，本页不引用。

## 对 wiki 的映射

- [paper-distributed-invariant-ekf-slam](../../wiki/entities/paper-distributed-invariant-ekf-slam.md)
- [多样成功示范、触觉工具链与预见式感知：具身智能小站 10-29 期 58 篇阅读坐标](../../wiki/overview/embodied-station-2026-10-29-58-papers-technology-map.md)

## 官方全文核对

- **固定原文：** <https://arxiv.org/pdf/2610.31221v1>
- **核对范围：** §II–IV 误差坐标构造和一阶一致性、§V 表 I–II、§VI。
- **通读：** 已完成

表 I 普通点图的双机位置 RMSE 为 1.49/0.55 m（Joint-CI），对照 Pose-CI 为 1.55/0.67 m；每方向每事件消息 4,792 B 对 216 B。

工程读法：只发送公共特征子集可控消息随共同特征数的平方增长。评测同时记录 NEES 和覆盖率：小 RMSE 不代表协方差可信。
