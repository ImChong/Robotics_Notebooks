# ADLIB：人形移动操作中的按需动作改编 | ADLIB: Agentic Motion Adaptation on Demand for Humanoid Loco-Manipulation with Improvised Behaviors

- **版本：** arXiv:2612.05833v1，2026-12-03 提交
- **作者：** Wontaek Kim、Daesol Cho、Jeongeun Park、Minjung Kim、Chan Lee、Jennifer G. Kim、Sehoon Ha
- **机构：** 佐治亚理工学院；Neuromeka
- **arXiv：** <https://arxiv.org/abs/2612.05833v1>
- **官方 HTML：** <https://arxiv.org/html/2612.05833v1>
- **官方 PDF：** <https://arxiv.org/pdf/2612.05833v1>
- **项目页：** <https://dnjsxor999.github.io/Agentic-Motion-Adaptation/>
- **核对范围：** 官方 PDF 共 19 页，核对正文、评测、结论及附录（§III–VI、图 6–9、附录的动作库、任务、基线和消融）；图表以官方 HTML 和 PDF 为准。
- **通读：** 已完成

## 核心摘录（归纳）

1. §III：LA 输出动作模板和目标；DM 选择几何可行选项，生成 Bézier 类手部运动修正，分流继续、编辑、重想。
2. 图 6：15 项仿真、150 回合，完整 ADLIB 80.7%，HuGo+ 36.7%；两类对照允许先改进再测。
3. 图 8 及附录：重编辑与重规划的消融落在不同任务类，编辑 39.3%/重规划 58.7% 是分别移除该能力后的总成功率。
4. §IV 的真机案例展示可行性，不是所有仿真任务在实体 Sprout 上的重复统计。

## 对 wiki 的映射

- [ADLIB：人形移动操作中的按需动作改编](../../wiki/entities/paper-adlib.md)
