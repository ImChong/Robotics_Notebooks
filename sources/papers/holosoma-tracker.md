# Holosoma-Tracker: Open, Reproducible, and Deployable Humanoid Whole-body Tracking

- **类型：** 技术报告（官方项目页预印本）
- **作者：** Jinkun Cao、Shibo Zhao、Adam Setapen、Guanya Shi、Karen Liu、Pieter Abbeel、Rocky Duan、Carmelo Sferrazza
- **机构：** 亚马逊（Amazon）Frontier AI & Robotics
- **正文：** [官方 PDF](https://amazon-far.github.io/holosoma-tracker/Holosoma_Whole_Body_Controller.pdf)
- **项目与代码：** [项目页归档](../sites/holosoma-tracker.md) · [发布分支归档](../repos/holosoma-tracker.md)
- **核对日期：** 2026-12-01
- **核对范围：** 27 页报告正文 §1–9、附录 A–L；重点交叉核对控制接口、训练数据、仿真终止协议、实机根漂移、遥操作统计和发布边界。
- **通读：** 已完成

## 要点与映射

- §3、附录 B：局部方向坐标下的密集姿态跟踪与带世界根位姿的闭环跟踪，分别对应详情页的核心原理与部署选择。
- §4、附录 D–E：五套公共动作源、HiPHI 逐片段重定向和平滑修复、物理质检；公共可获取不等于统一开放许可。
- §5–7、附录 A、F–L：以同一仿真评测入口重放不同策略，再用 G1 真机动捕和四名遥操作员的评测补充分数边界；误差、完成率和漂移必须分别读。
- §6.2、附录 C：FastSAC 与 SuperMimic 是成本/指标不同的实验配方，不是已验证等效的 PPO 替代品。

[知识节点](../../wiki/entities/paper-holosoma-tracker.md)
