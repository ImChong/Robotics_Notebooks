# CanonMimic: A Canonical Interface for Zero-Shot Motion Tracking on Unseen Humanoids

- **原文：** [arXiv v1](https://arxiv.org/abs/2612.17317v1) · [PDF](https://arxiv.org/pdf/2612.17317v1) · [HTML](https://arxiv.org/html/2612.17317v1) · [作者资料](https://canonmimic.github.io/)
- **通读：** 已完成
- **范围：** arXiv v1 正文与相关实验附录，重点核对原文规范接口、表 II、限制段。
- **作者/维护方：** Gaoxiang Zhao、Geng Chen、Lingjie Liu（宾夕法尼亚大学）。

## 核对记录

- 方法：统一动作缩放、骨盆观测和髋中点基座，再用腿长与重量归一化机体描述；用程序化变体和可微世界模型训练共享策略。
- 实验或发布证据：表 II 在 16 种留出仿真机体上测试每种 9,049 条可重定向片段；三种子均值 94.4%，同样用 300 个训练机体的形态条件基线为 69.9%。项目页 98.5% 是八种机体更长训练的单种子结果。
- 边界：全为仿真；交互演示可访问，公开训练代码与权重未核实。移植时需单独校验动作单位、轴向和力矩限幅。
