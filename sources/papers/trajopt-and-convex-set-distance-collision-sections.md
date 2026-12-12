# Convex set distance and collision-avoidance constraints（原文章节）

- **凸集合距离：** Stephen Boyd 与 Lieven Vandenberghe，*Convex Optimization*，[作者 PDF](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf)，印刷页 402–405 的 §8.2 全节，含式 (8.3)–(8.6)；SHA-256 `40d976c83c18cce1900eff8c41bd5ad408c102b813af39d05ff85678ccf8d76e`。
- **轨迹碰撞约束：** John Schulman 等，*Motion Planning with Sequential Convex Optimization and Convex Collision Checking*，IJRR 2014，[DOI](https://doi.org/10.1177/0278364914528132) · [作者托管 PDF](https://people.eecs.berkeley.edu/~pabbeel/papers/2014-IJRR-trajopt.pdf)；§4 全节（PDF 正文页 5–8，式 (5)–(21)、图 2–6）；SHA-256 `1675c4418345a76a88d9925a21b1dc43037c8394abf7fbd170c5ff3d304d8131`。
- **通读：** 已完成
- **核对范围：** 完成上述两段各自的全过程核对；归档对象是两节定义与推导，不表示通读整本教材或准备 TrajOpt 复现。教材的集合距离无符号且不度量穿透；论文将分离和穿透区分，说明离散、连续检查与近似梯度的条件，并披露其示例省去的转动修正及连续自碰撞限制。SDF、GPU 和机器人验收属于 wiki 的工程扩展，不是这两段文字的实验结论。
