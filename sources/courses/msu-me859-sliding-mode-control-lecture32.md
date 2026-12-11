# MSU ME/ECE 859 · Lecture 32: Robust Stabilization — Sliding Mode Control

- **发布方：** Michigan State University，2010 年春季。课程索引说明讲义由 Hassan K. Khalil 编写，Jongeun Choi 修改。
- **原文：** [官方课程讲义索引](https://www.egr.msu.edu/classes/me859/jchoi/2010/lecture/index.html)；[第 32 讲完整 PDF](https://www.egr.msu.edu/classes/me859/jchoi/2010/lecture/Lect_32.pdf)。
- **核对范围：** 2026-12-12 通读第 32 讲全部 17 页；含二阶例子、到达条件、有效域、抖振、饱和边界层与层内平衡点。未复现实验。
- **通读：** 已完成

## 原文要点

- 二阶例用滑模变量选定面内行为，再用其平方的 Lyapunov 函数分析到达。结论依赖控制增益正下界和扰动上界，在满足假设的有效域内成立。
- 标称项可以降低切换项需覆盖的残差。符号函数换成饱和函数后，边界层外可维持相应趋近性质；层内闭环不同于理想滑模，平衡点可能偏离原点。
- 讲义推导以连续时间例子为主，不为采样、力矩限幅、未建模共振或任意扰动方向直接提供保证。

## Wiki 映射

- [滑模控制](../../wiki/methods/sliding-mode-control.md)
