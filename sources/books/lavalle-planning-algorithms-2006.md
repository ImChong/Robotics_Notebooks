# LaValle · Planning Algorithms（2006）

- **作者：** Steven M. LaValle
- **出版：** Cambridge University Press, 2006（ISBN 9780521862059）。
- **官方入口：** <https://lavalle.pl/planning/>；[作者 PDF](https://lavalle.pl/planning/bookbig.pdf)。
- **核对范围：** 2026-12-25 下载作者在线 PDF（1023 PDF页、SHA256 d65cbc06bdb16bb67755e435add3bffa43eee2cee5bc1c3b61ce3028dd9c6349），核对目录与前言、§5.5 RDT/RRT 探索算法开头及图5.16–5.20，§5.6.1 PRM 预处理/查询、图5.25–5.26、§14.1 Formulation14.1。没有逐章通读这部教材，也没有运行教材配套算法。
- **通读：** 已完成
- **对应实体：** [Planning Algorithms](../../wiki/entities/painode-028-planningalgorithms.md)

教材四部分分别为导论（离散搜索）、运动规划（C-space、采样/组合、多机器人、反馈）、决策理论（不确定性、信息状态）、微分约束规划（动力学、kinodynamic、系统理论）。RDT 通过稠密序列逐步连到已有树；随机序列是 RRT 特例。PRM 用预处理路线图服务多个查询，局部连边仍须碰撞验证。微分约束下的状态空间可来自 C-space 或相空间，需在输入约束和状态转移方程下求时间控制轨迹。不能以几何路径的无碰撞保证动力学可执行。
