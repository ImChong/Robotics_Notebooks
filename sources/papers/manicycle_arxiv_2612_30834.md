# ManiCycle: Closing the Loop on Policy Self-Improvement with Weight Editing

- **类型：** paper
- **机构：** 清华大学
- **作者：** Guangqi Jiang、Guanxing Qu、Ningyue Wang、Mengyu Chen、Jia Jia、Huazhe Xu、Xueyan Zou
- **日期：** 2026-12-18（arXiv v1 投稿）
- **arXiv：** [2612.30834v1](https://arxiv.org/abs/2612.30834v1)
- **原文：** [HTML](https://arxiv.org/html/2612.30834v1) · [PDF](https://arxiv.org/pdf/2612.30834v1)
- **核对范围：** arXiv v1 HTML § I–VI、表 I–II、图 1–6 和附录 A–B。另核对官方项目页及其代码入口，见下方配套归档。
- **项目配套：** [官方网站归档](../sites/manicycle.md) · [开源实现归档](../repos/manicycle.md)
- **通读：** 已完成

## 原文要点

- 方法：从试验记录找首次偏离，再选择补采示范、局部权重编辑或修正执行接口。
- 结果：17 个 LIBERO 任务共 372 个留出起点，初始 64.52%，一轮后 79.57%，两轮后 84.68%；随机起点补采对照为 74.19%。真机双臂 xArm 交杯 2/13→10/13、放碗 9/13→11/13。§V 与图 6 中的 20/40/60 条示范是 SO-101 硬币插槽条件，插槽成功数分别 0→5、7→12、12→13（各 13 次）；60 条条件需在原始 9 条示范上微调后再编辑。2026-12-28 复核 arXiv 提交历史仍只有 v1，补齐上述条件。
- 证据边界：第二轮修复 22 个起点也引入 3 个失败；13 次真机试验不宜外推。配置任务及工位需要前置工作，硬币滑落案例有人取回，不能理解为所有试验全程无人干预。
- **对 wiki 的映射：** [ManiCycle：从执行失败到定向示范与策略权重修补](../../wiki/entities/paper-manicycle.md)
