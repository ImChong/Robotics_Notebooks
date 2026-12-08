# 超越运动先验：面向可泛化人形跑酷的对抗力先验 / Beyond Motion Priors: Adversarial Force Priors for Generalizable Humanoid Parkour

- **类型：** 论文（arXiv 预印本）
- **论文：** [arXiv:2612.07133v1](https://arxiv.org/abs/2612.07133v1) · [PDF](https://arxiv.org/pdf/2612.07133v1) · [HTML](https://arxiv.org/html/2612.07133v1)
- **日期：** 2026-12-04
- **作者：** Haizhou Wang、Yiting He、Chaoyue Xing、Cailan Ling、Yulong Fu、Daqi Liu、Yiding Ji、Chencheng Dong
- **机构：** 香港科技大学（广州）、智元机器人、澳大利亚国立大学
- **核对范围：** 通读 v1 PDF 全 8 页，包含正文 I–V、图 1–3、表 I–IV 和机械特征附录；以 PDF 为准补核 HTML 未列出的附录。
- **通读：** 已完成
- **开放状态：** 截至 2026-12-08，作者论文未列本项目代码、项目主页、权重或参考轨迹下载，公开检索未核实官方实现。论文页面 CC BY 4.0 不代表软件或训练数据有同样许可。
- **对 wiki 的映射：** [AFP 人形跑酷](../../wiki/entities/paper-afp-humanoid-parkour.md)

## 核对要点

- §III-B：追踪器在 MJLab 重复执行单条 100 cm 跑酷参考，收集仿真力和加速度；参考集另外包含前走、后走、站立，不是仅有一条训练轨迹或不用追踪器。
- §III-C/D：两个判别器用障碍轴向相对位置和所在侧进行 FiLM 调制，后续以固定窗口学习运动与物理交互；这些条件以及力均不是部署输入。
- 表 III：四项边界设置共 400 次仿真、20 次实机。高度、角度分开改变；实机单次失败来自 130 cm 正对箱体。
- 表 IV：性能与最大成功范围分开测试。固定条件 Full AFP 和 AMP + Force 同为 100%；高度增量与角度端点只表明至少有一次成功。
- 附录：环境作用于刚体的合力使用与原始记录相反的符号；力及刚体加速度旋转到躯干系，重力单独投影到骨盆系。
