# A Survey of Iterative Learning Control · Bristow, Tharayil & Alleyne

- **作者：** Douglas A. Bristow、Marina Tharayil、Andrew G. Alleyne。
- **刊物：** IEEE Control Systems Magazine 26(3), 96–114，2006 年 6 月。
- **原文：** [出版社与 DOI](https://doi.org/10.1109/MCS.2006.1636313)；[罗马第一大学 Robotics 2 课程公开的论文全文副本](https://www.diag.uniroma1.it/~deluca/rob2_en/A_survey_of_iterative_learning_control_CSMag_2006.pdf)。
- **核对范围：** 2026-12-12 阅读 19 页论文正文、相关框文、公式与实物例图；未复现实验。以论文正文为一手来源，不把后续讲义当作论文实验。
- **通读：** 已完成

## 原文要点

- 式 4 使用两个索引：单次内的采样与各次作业间的迭代。每个回合结束后可利用完整误差轨迹；Q 滤波器作用于经过学习修正的前馈输入。回合内反馈仍处理非重复扰动。
- 论文分别在有限时域的堆叠表示和无限时域频域近似中讨论稳定性、跟踪极限、学习暂态和鲁棒性。谱半径小于 1 保证相应有限维迭代渐近稳定，未必避免暂态放大；对误差传播算子的收缩条件更强。
- 对照四种设计：PD 型、被控对象逆、H∞、二次代价最优。降低 Q 滤波带宽能压制不可靠频段的学习，也可能提高最终残差；延迟误配和初始条件变化需另行处理。
- 微尺度机器人沉积台 x 轴例（图 8–10）报告 50 次学习迭代后，相比同场景反馈加参考前馈，最大误差降低 85%、均方根误差降低 92%；不外推到未测试轨迹或其他平台。

## Wiki 映射

- [迭代学习控制](../../wiki/methods/iterative-learning-control.md)
