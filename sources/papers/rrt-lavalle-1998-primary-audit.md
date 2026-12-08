# Rapidly-Exploring Random Trees: A New Tool for Path Planning

- **类型：** 论文原文
- **原文：** <https://lavalle.pl/papers/Lav98c.pdf>
- **通读：** 已完成
- **核对范围：** LaValle 1998 年 TR 98-11（作者存档，原文构造伪代码和性质）；对照作者《Planning Algorithms》§5.5 的采样扩展解释。

## 原文核对

RRT 每轮随机采样，在已有节点中找距离最近者，再用可行输入沿运动方程进行短时扩展；几何特例可用碰撞检测过的线段。由最近邻的 Voronoi 区域造成探索偏好：大面积未覆盖区域更容易选中边界节点。在相应采样和可达条件下可讨论概率完备，但固定预算不保证成功，基本 RRT 也不提供最优性。

对应[知识页](../../wiki/methods/rrt.md)。
