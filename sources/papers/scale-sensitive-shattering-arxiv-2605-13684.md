# Scale-Sensitive Shattering: Learnability and Evaluability at Optimal Scale

- **论文：** [摘要与版本记录](https://arxiv.org/abs/2605.13684v2) · [v2 PDF](https://arxiv.org/pdf/2605.13684v2) · [Google Research 论文页](https://research.google/pubs/scale-sensitive-shattering-learnability-and-evaluability-at-optimal-scale/)。
- **作者：** Shashaank Aiyer、Yishay Mansour、Shay Moran、Han Shao、Tom Waknine。
- **机构：** 马里兰大学学院公园分校、特拉维夫大学、以色列理工学院、谷歌研究院（按 v2 首页）。
- **版本：** 2026-05-13 首稿，2026-09-29 v2。
- **会议：** NeurIPS 2026 主会最佳论文（巴黎），见[组委会公告](https://blog.neurips.cc/2026/12/08/neurips-2026-best-paper-awards/)。
- **核对范围：** v2 PDF 全文：§1 的三个主结果与定义、§2 相关工作、§3 证明概述、§4 覆盖数和学习/压缩证明、§5 IPM 上下界及有限域边界。
- **通读：** 已完成

## 摘录与映射

1. **定理 1、引理 1–4：** 把实值函数在样本上的高低响应编码成含未定义位的部分二元概念；用完整二元函数补全、递归细分覆盖，避免由装包转覆盖的尺度放大。由此在绝对损失下区分一致收敛的尺度 γ 和不可知学习的尺度 γ/2。对 wiki 的映射：[尺度敏感打散](../../wiki/entities/paper-scale-sensitive-shattering.md)。
2. **定理 2、命题 4：** 临界尺度的半值决定线性经验熵何时能转入次线性；在严格大于两倍临界值的粗尺度区域，有限样本压缩把对数平方上界推进到普通对数。半临界点本身有反例，不能通过取连续极限自动补上。对 wiki 的映射：[深度学习基础](../../wiki/concepts/deep-learning-foundations.md)。
3. **定理 3、命题 1：** 有界 IPM 能估计距离时可强评估；否则仍有两候选模型的 3-弱评估保证，且不能统一降低到小于 3。下界通过在打散集上构造几乎等比例的全变差子问题获得。对 wiki 的映射：[AI 基准评测](../../wiki/methods/ai-benchmark-evaluation.md)。

该论文提供理论构造与证明；未在论文、作者发表页或机构页面找到配套实验代码、训练数据或独立运行入口。
