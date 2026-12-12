# MIT Underactuated Robotics：轨迹优化中的伴随方程

- **官方来源：** Russ Tedrake，[第 10 章 Trajectory Optimization](https://underactuated.mit.edu/trajopt.html)。
- **通读：** 已完成
- **核对范围：** 第 10 章有关 Direct Shooting、Computing gradients、无状态约束直接打靶、伴随方程的乘子推导与 Multiple Shooting 小节；不是整门课或 Drake 运行时验证。
- **核对要点：** 用实际离散一步映射的 Jacobian 算反向乘积。讲义的乘子编号与本页相差一位，但终端边界与梯度相同。多重打靶用等式约束接续分段。
