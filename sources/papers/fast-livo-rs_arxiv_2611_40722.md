# FAST-LIVO-RS: Rolling-Shutter Aware LiDAR-Inertial-Visual Odometry

- **作者：** Haoda Zhu、Xiangyu Hong、Chunran Zheng、Haotian Li、Fu Zhang。按 v2 署名：Zhu、Zheng、Li、Zhang 属香港大学；Hong、Li 属 Spatial Robotics Limited。
- **版本：** [arXiv:2611.40722v2](https://arxiv.org/abs/2611.40722v2)，2026-12-01；[PDF](https://arxiv.org/pdf/2611.40722v2)；[IEEE Robotics and Automation Letters](https://doi.org/10.1109/LRA.2026.3747596)。
- **项目：** [MaRS Lab 官方展示仓（固定提交）](https://github.com/hku-mars/FAST-LIVO-RS/tree/337ab31af8d5c8fd8d4c29109dcfa198067a09b0)，含接收稿、图和演示；[作者项目入口](https://haodazhu.com/projects/fast-livo-rs/)同指向该研究。展示仓 12 月 3 日更新首批代码申请处理进展，代码仍按申请分发；两个自采数据包及外参尚无公开下载。12 月 9 日核查，未提交申请。
- **核对范围：** 通读 v2 8 页（I–VII），核对 Fig. 1–7、Table I–IV 及 §IV 状态增广、条件线性化和地图维护；交叉核对官方展示仓与 GrandTour 数据入口。未执行源码或数据回放。
- **通读：** 已完成

## 回查位置

- §IV-C–E：运动自适应克隆与协方差分块；逐行投影、插值和直接光度更新。
- §IV-F–G：参考 patch 的行几何、点云着色、旋转去畸变与 3DGUT。
- §V–VI：自采 9 条与 GrandTour 4 条；Table II 与同步双相机的 Table IV 不是同一协议。
- [GrandTour 官方数据入口](https://grandtour.leggedrobotics.com/dataset)。
- [知识节点](../../wiki/entities/paper-fast-livo-rs.md)。
