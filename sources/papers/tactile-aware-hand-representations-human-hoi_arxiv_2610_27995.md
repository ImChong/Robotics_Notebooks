# Tactile-Aware Hand Rep（arXiv:2610.27995）

> 来源归档（paper）

- **标题：** Learning Tactile-Aware Hand Representations from Human Hand-Object Interaction Data
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.27995>
- **PDF：** <https://arxiv.org/pdf/2610.27995>
- **作者：** Yeonguk Yu, Jaehong Kim, Byungok Han
- **arXiv 评论栏：** 9 pages, 4 figures

- **入库日期：** 2026-10-26
- **一句话说明：** 从人手与物体交互数据中学习触觉感知手部表示。

## 开源状态

- arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布）（2026-10-26，仅核对 arXiv 摘要页）

## 核心摘录

1. **策展来源：** [【10.19-10.23前沿论文动态】Manipulation 37篇](../blogs/wechat_senlanke_weekly_manipulation_2026-10-19_23.md)
2. **周报所述问题：** 人类手部操作数据包含丰富的接触行为，但单纯学习手部姿态，难以完整表示手与物体之间的触觉交互。
3. **周报所述创新点：** 将触觉相关信息引入手部表示学习，使模型能够从人手与物体交互数据中学习更适合接触操作的手部特征。
4. **arXiv 摘要（英文节选）：** Tactile representation learning for dexterous manipulation often requires substantial robot-side data collection, limiting its scalability across different hands and sensors. We explore whether large-scale human hand-object interaction (HOI) data can provide a useful prior for robotic tactile learning. To this end, we propose HuTact, a framework that pretrains tactile-aware hand representations from human HOI data without requiring real tactile signals during pretraining.

**对 wiki 的映射**

- [paper-tactile-aware-hand-representations-human-hoi](../../wiki/entities/paper-tactile-aware-hand-representations-human-hoi.md)

## 作者全文核对

- **固定全文：** <https://arxiv.org/pdf/2610.27995v1>
- **核对范围：** 9 页作者全文；方法、实验协议、结果与适用边界，表格或补充细节见下。
- **通读：** 已完成

表 I 为 9 次运行的 Macro-F1 均值；Revo2 域内抓取预测最终轮从 Scratch 的 88.23 增至 HOI 加机器人中期训练的 93.29，OOD 标准差约 9.52；最后轮与按每 10 轮平均两列不可混用。

拟接触不包含完整物理接触量，且输入要求手和物体网格。论文限制在 Revo2 双臂平台，下游感知 F1 不能当作闭环操作成功率。
