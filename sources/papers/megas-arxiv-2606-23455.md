# MeGAS: Thermomechanical Dynamic Gaussian Splatting for Thermophysical Scene Editing

- **作者：** Zesong Yang、Yuanhang Lei（共同贡献）、Liyuan Cui、Yihang Chen、Jiaer Huang、Boming Zhao、Peter Yichen Chen、Hujun Bao、Zhaopeng Cui（通讯）。
- **机构：** 浙江大学 CAD&CG 实验室、英属哥伦比亚大学。
- **论文原文：** [arXiv 2606.23455v1 HTML](https://arxiv.org/html/2606.23455v1) · [PDF](https://arxiv.org/pdf/2606.23455v1)；初稿 2026-06-22。
- **会议：** [ECCV 2026 官方海报条目](https://eccv.ecva.net/virtual/2026/poster/3980)。
- **作者项目页：** [项目及视频](https://zju3dv.github.io/MeGAS/)；[带附录的作者 PDF](https://zju3dv.github.io/MeGAS/sources/pdf/ECCV26-MeGAS.pdf)。
- **查阅日期：** 2026-12-07。
- **通读：** 已完成
- **核对范围：** 作者项目 PDF 32 页的正文与补充材料 A–J，核对方法、代码与 Viewer 链接、用户研究、独立 Houdini 仿真参考及分模块运行时间；对照 arXiv v1 HTML。

## 原文证据索引

| 原文位置 | 证据 |
|---|---|
| §4.1／算法 1 | 给每个高斯加温度；MPM 的粒子—网格传输携带热状态，网格热更新为 LBM，按阈值从固态弹性切换到熔融黏塑性，形变梯度回写高斯协方差 |
| §4.2 | 均匀性正则、内部可见浮点过滤、基于射线的粒子体积填充，变形时基于局部隐式面的自适应表面增密 |
| §5.1／表 1 | 4–1 名次均分：MeGAS 3.731／3.654／3.577；AutoVFX 2.692／2.154／2.385；依次为物理观感、照片真实感、多视角一致性，不是热物理计量 |
| §5.2／图 8 | 共用 MPM–LBM 模拟条件，比的是各高斯渲染方案的大形变伪影 |
| §5.3–5.4／图 11、13–14 | 以初始全部熔融作相变消融，冷却再凝固、复杂碰撞与多物体热交互为演示 |
| §6 | 相变阶段的材料外观变化未建模 |

对应：[MeGAS 知识详情](../../wiki/entities/paper-megas-2606-23455.md)。

- 附录 F：27 人各评看 24 段视频，属于排序式主观评价。
- 附录 D：RTX 4070 12 GB，单模块调用计时，不等于完整动画一帧的总耗时。
- 附录 G：独立 Houdini 仿真提供共同热源与边界条件下的参考，几何指标不构成实物测温、受力或材料定量验证。
