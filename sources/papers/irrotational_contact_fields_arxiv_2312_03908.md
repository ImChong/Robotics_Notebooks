# Irrotational Contact Fields

- **类型：** 论文。
- **作者与机构：** Alejandro Castro、Xuchen Han、Joseph Masterjohn，丰田研究院（Toyota Research Institute）。
- **版本：** arXiv:2312.03908，2023-12-06 首次提交；以 2025-07-15 的 v3 为技术引用版本。
- **原文：** [版本说明](https://arxiv.org/abs/2312.03908v3) · [HTML 全文](https://arxiv.org/html/2312.03908v3) · [PDF](https://arxiv.org/pdf/2312.03908v3)。
- **实现：** [Drake 的 ICF C++ 目录](https://github.com/RobotLocomotion/drake/tree/e846fe231602e2702b17a519d347f439f7253773/multibody/contact_solvers/icf)，固定提交 e846fe231602e2702b17a519d347f439f7253773 为后续 DrakeWarp 文档使用的对照，不视作论文实验快照。
- **核对范围：** 全文 §I–XIII 和附录 A–B；重点核对表 I、图 5–7、式 28–29、§XII 应用及固定 C++ 求解入口。
- **通读：** 已完成

| 原文位置 | 核对记录 |
| --- | --- |
| §III–VI、附录 A–B | 从步进后的接触速度与冲量构造势函数；SAP、Lagged、Similar 属于同类凸近似，分开处理无旋性和凸性；附录涉及软范数与各向异性摩擦。 |
| §VII–IX | 表 I 比较滑动偏置、一致性和法切强耦合；撞击阶段的摩擦正则化涉及条件数，势垒讨论不等于实现了所有势垒形式。 |
| §X–XII | 步初查询几何，牛顿迭代读同轮几何近似；梯度管线复用收敛附近 Hessian 分解。传送带、落球、滑杆为诊断，另有散落物、抓持、BarrettHand、iLQR 和 FEM 仿真。 |
| [固定 C++ 实现](https://github.com/RobotLocomotion/drake/blob/e846fe231602e2702b17a519d347f439f7253773/multibody/contact_solvers/icf/icf_solver.cc) | 对照 SolveWithGuess、CalcData、ComputeSearchDirection 和 PerformExactLineSearch。未执行 C++ 仿真。 |
