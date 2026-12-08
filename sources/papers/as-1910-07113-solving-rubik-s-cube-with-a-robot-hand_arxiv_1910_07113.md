# Solving Rubik's Cube with a Robot Hand

- **类型：** 论文原文
- **arXiv 与版本：** <https://arxiv.org/abs/1910.07113v1>
- **PDF：** <https://arxiv.org/pdf/1910.07113v1>

- **通读：** 已完成
- **核对范围：** 通读 arXiv:1910.07113v1 正文第 1–11 节、算法 1–6、表 1–22 与附录 A–E

## 原文核对

- 表 6 的固定公平打乱需要 43 个翻转或旋转子目标。10 次试验中，视觉估计位姿加 Giiker 估计面角完成 2 次，纯视觉面角完成 0 次。附录表 21 逐次列出成绩，纯视觉配置的最好记录是 31 个子目标。
- ADR 根据边界环境上的表现扩张参数分布。魔方求解器提出子目标，灵巧手策略使用观测推进子目标；低层执行、状态估计和求解各有失败来源。
- 对应条目：[Solving Rubik's Cube with a Robot Hand](../../wiki/entities/paper-as-1910-07113-solving-rubik-s-cube-with-a-robot-hand.md)
- 官方项目页核查：[as-1910-07113-solving-rubik-s-cube-with-a-robot-hand-project](../sites/as-1910-07113-solving-rubik-s-cube-with-a-robot-hand-project.md)。
- 源码运行入口：[openai-robogym](../repos/openai-robogym.md)。
