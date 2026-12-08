# ReMoMask-2: Latent Retrieval-Augmented Masked Motion Generation

- **原文：** [arXiv:2609.08365v1](https://arxiv.org/abs/2609.08365v1) · [HTML](https://arxiv.org/html/2609.08365v1) · [PDF，19 页](https://arxiv.org/pdf/2609.08365v1)，2026-09-08 提交。
- **作者与机构：** Yiran Wang（悉尼大学）、Zeyu Zhang、Hao Tang（北京大学）、Ling Shao（中国科学院大学 UCAS-Terminus AI Lab）。
- **项目：** [官方项目主页](https://aigeeksgroup.github.io/ReMoMask-2/) · [代码与权重归档](../repos/remomask-2.md)。
- **核对范围：** 2026-12-08 核对 v1 §I–VII、方法图 3–4、统一评估表 III–IV、检索和量化深度消融、附录 A–B。附录 B 指名 ReMoMask，未将偏好结果重新归给 ReMoMask-2。
- **通读：** 已完成

## 原文数据口径

- 表 IV 在统一协议下重复 20 次，报告均值和 95% 置信区间；第一代结果为作者用公开检查点复跑或依配置训练所得，不沿用第一篇论文中的表格值。
- HumanML3D 上单阶段动作生成 FID 0.042，基础码本直接重建 FID 0.064，是生成分布与重建分布两件事，不能解读为逐样本精度超过重建。
- 官网与源码演示不能替代对缺少相似动作的域外输入、真机运动可行性或实时控制的实测。
