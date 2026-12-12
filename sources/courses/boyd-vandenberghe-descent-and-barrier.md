# Convex Optimization — descent directions and logarithmic barrier

- **作者：** Stephen Boyd、Lieven Vandenberghe；Cambridge University Press，2004。
- **原文：** [作者发布页](https://web.stanford.edu/~boyd/cvxbook/) · [官方 PDF](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf)。
- **通读：** 已完成
- **核对范围：** §9.2、§9.4 的范数定义与 §9.4.1 欧氏/二次范数方向，§11.2 中心路径及对偶间隙、§11.3.1 障碍法外层。非整书通读。PDF SHA-256：`40d976c83c18cce1900eff8c41bd5ad408c102b813af39d05ff85678ccf8d76e`。
- **结果：** 欧氏范数以负梯度为非归一化最速方向，二次范数则为预条件方向；回溯先保证候选点在目标定义域。对数障碍要求不等式严格可行，中心路径精确解 `x*(t)` 的凸对偶间隙为约束条数除以参数 `t`；它不是对任意非凸、提前停止的子问题给出的证书。
