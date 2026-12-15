# Numerical Optimization (2nd ed.) — secant updates, step length and constraint penalties

- **作者：** Jorge Nocedal、Stephen J. Wright；Springer，2006。
- **原文：** [出版社](https://doi.org/10.1007/978-0-387-40065-5) · [作者目录](https://users.iems.northwestern.edu/~nocedal/book/toc.html) · [原书 PDF 镜像](https://convexoptimization.com/TOOLS/nocedal.pdf)。
- **通读：** 已完成
- **核对范围：** §3.1 的 Armijo/Wolfe 条件、§6.1 BFGS（割线、更新、实现）、§7.2 的 L-BFGS 小节（算法 7.4–7.5），§10.2–10.3 的线性最小二乘分解、Gauss–Newton 及 Levenberg–Marquardt，§17.1 二次罚的目标和病态性、§17.3 等式增广拉格朗日的算法框架（式 17.35–17.39）。这是正文所列范围的核对，不是整书通读。PDF SHA-256：`6ee55b7f3fb579af7004a0f957a0a0c44013ad55411af4923db680d24c4d1c75`。
- **结果：** 单用充分下降不能代替曲率条件；BFGS 的局部超线性不能只由“光滑凸”推出；二次罚残差通常随罚系数增加而缩小，等式 ALM 则用乘子估计减小残差，不能只看内层目标。
- **符号：** 原书等式 ALM 使用减号乘子项和减号更新；本库用加号乘子项与加号更新，乘子互为相反数。

## 最小二乘算法补核

§10.2 给出线性最小二乘的正则方程、QR 与 SVD，§10.3 的 GN 用线性化残差构造步长，可通过线搜索稳健化。LM 把同一个局部残差模型放进信赖域，阻尼参数由该步与域半径的关系决定。秩亏和尺度问题分析见定义 10.28 与引理 10.2。
