# Planar and 6DoF Grasp Detection 一手资料归档

- **原文：** [作者或项目维护方资料](https://arxiv.org/abs/1905.10520)
- **核对范围：** 通读 Mousavian 等 6-DOF GraspNet arXiv v2 §§1–5、图表、仿真与真机协议，并对读 Morrison 等 GG-CNN arXiv v2 全文 §§I–VII（平面表示、传感与动态抓取）。
- **通读：** 已完成

平面抓取常以像素、夹爪矩形、角度和宽度表示并假定进给方向；空间抓取给 SE(3) 夹爪位姿，另检查进给路径与手指扫掠。

对 wiki 的映射：[平面与 6DoF 抓取检测](../../wiki/methods/planar-vs-spatial-grasp-detection.md)。

- **平面抓取参照：** [GG-CNN 作者版](https://arxiv.org/pdf/1804.05172v2)。

## 全文复核

平面抓取中的像素角度和宽度匹配，不等于三维候选的可达/碰撞检查；两篇的真机成功指标按各自对象组、夹爪和 lift 判据单独引用。
