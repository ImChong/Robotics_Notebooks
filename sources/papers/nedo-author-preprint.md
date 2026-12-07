# Neural Deformable Optimizer

- **作者：** Jingyu Zhou、Chenyang Zhou（同等贡献）、Junjie Cao、Miles Macklin、Anka He Chen。
- **机构：** 大连理工大学、NVIDIA。
- **原文：** [作者 PDF](https://zhoujingyu.com/nedo.pdf) · [项目页与交互演示](https://zhoujingyu.com/nedo/) · [官方仓库](https://github.com/zhojyu/nedo)。
- **查阅日期：** 2026-12-07。
- **通读：** 已完成
- **核对范围：** 作者 PDF 22 页，正文与补充材料 A–D；未把仓库发布日期当成论文正式发表时间。

| 证据位置 | 内容 |
|---|---|
| §3、图 4 | 以隐式 Euler 增量势能的梯度和短历史为输入，GNN 给出每次顶点更新，推理经 DAT 截断 |
| §4.1–4.2、图 15 | 只用单层服装训练；多层、Franka 折叠、体网格和其他能量项是仿真泛化 |
| §4.3、表 1、附录表 4 | 两层 45.4K 三角面，5 次和 20 次迭代分别为 64.98 和 28.40 有效 FPS；Breakdancing 的 5 次配置失败 |
| §4.4–5、附录 D | 区分同时间预算的残差、同迭代次数的收敛和最终视觉结果 |
| 局限与附录 C | 接触检测和截断主导两层案例的计算开销；截断可能暂时阻止指定人体动画 |

对应：[NeDO 知识详情](../../wiki/entities/paper-nedo.md)。
