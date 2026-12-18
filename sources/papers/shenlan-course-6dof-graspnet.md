# 6-DOF GraspNet: Variational Grasp Generation for Object Manipulation

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/1905.10520) · [arXiv 摘要](https://arxiv.org/abs/1905.10520)
- **核对范围：** arXiv v2 全文 11 页，§§1–5、图 1–13、表 1–2；核对采样和评分、FleX 训练、消融及 17 个对象的真机试验；另附视频不作为全文。
- **通读：** 已完成
- **版本指纹：** SHA-256 `d3f2762194a913fc8a26b4dba4fc9eac31f4631a0544f67c7ebd5705de24f9bc`。
- **作者仓入口：** [6dof-graspnet 固定提交](https://github.com/NVlabs/6dof-graspnet/tree/cd08b6c559e51a187ab65faea6415f51239808b8)。已核其公开 HEAD；未核全量源码或权重，本轮不画运行调用时序。

## 核心摘录（归纳）

1. 方法：将同一物体的多个有效抓取视为多峰分布，生成器从潜空间采样，再用独立评价器筛查与优化。
2. 指标与条件：论文分别测覆盖率、候选质量与真机抓取；不是后续 GraspNet-1Billion 数据集。
3. 使用边界：只渲染常见视点不足以替代对未观测几何的验证；演示依赖对象点云与实际机器臂执行。

对 wiki 的映射：[6-DOF GraspNet：生成空间抓取候选](../../wiki/entities/paper-6dof-graspnet.md)。

## 全文复核

真机 Franka Panda 与 D415，17 物体 × 三种稳定姿势共 51 次，抬高 10 cm 未掉落为通过；方法 45/51、GPD 24/51。表 1 的 90% 是按物体类别宏平均，不是全回合的 88%。
