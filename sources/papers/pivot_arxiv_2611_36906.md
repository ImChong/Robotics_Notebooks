# PIVOT: Learning Cooperative Humanoid Loco-Manipulation in Confined Spaces

- **类型：** paper（arXiv 预印本）
- **作者：** Amir Hossain Raj、Dibyendu Das、Harsh Rangwala、Xuesu Xiao（原文标注 Das 与 Rangwala 同等贡献）
- **机构：** 乔治梅森大学（George Mason University）计算机科学系
- **版本与日期：** arXiv:2611.36906v1，2026-11-27
- **原文：** [摘要与版本记录](https://arxiv.org/abs/2611.36906v1) · [PDF](https://arxiv.org/pdf/2611.36906v1) · [HTML](https://arxiv.org/html/2611.36906v1) · [论文排版源包](https://arxiv.org/src/2611.36906v1)
- **核对范围：** v1 公开 PDF 全 10 页、正文 §1–5、图 1–11 与参考文献；与 HTML 交叉核对。同版本源包内的补充 TeX 是通用模板且未被正文纳入，不含论文提到的 VR 接口、数据配比和优化细节。本归档的阅读范围是实际公开的论文全文，不包含这些未找到的技术材料。
- **通读：** 已完成
- **开放状态（2026-12-04）：** 原文 CC BY 4.0；未查到与该论文对应的官方项目页、可执行代码、权重、训练数据或独立补充材料。排版源包不是算法实现。

## 核心证据

1. **共同载荷是动作和观测的参考系（§2.1–2.2，图 3）。** 一次预测同时输出载荷未来的相对位姿和两个载体的骨盆位姿；两个机器人各自的 RGB、LiDAR 经运动学对齐到同一载荷系。候选动作的净空评分覆盖载荷与两人的保守身体包络。→ 对 wiki 的映射：[PIVOT 详情](../../wiki/entities/paper-pivot-cooperative-humanoid-transport.md) 和 [移动操作](../../wiki/tasks/loco-manipulation.md)。
2. **成对示范的用途不同（§2.3–2.4，图 4、10–11）。** VR 动作窗口给特权教师提供风格先验；物理重放成功的中间状态可做重置，也能给视觉学生提供标签。DAgger 教师标注、真实双机遥操作和仿真 RL 后训练分别解决不同问题。→ 对 wiki 的映射：[教师学生与 DAgger](../../wiki/methods/teacher-student-dagger-training.md)。
3. **完成与无接触是两个指标（§3，图 6–9）。** 论文报告仿真留出布局和载荷上 91.5% 完成、83.6% 无接触完成；双 G1 真机分别为 16/20、9/20，专家遥操作为 18/20、12/20。论文报告的平均时间 48 秒 vs 95 秒不能替代成功率。→ 对 wiki 的映射：[PIVOT 的实验与评测](../../wiki/entities/paper-pivot-cooperative-humanoid-transport.md#实验与评测)。
