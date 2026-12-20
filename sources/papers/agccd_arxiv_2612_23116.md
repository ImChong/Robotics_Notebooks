# AGCCD：可追踪失败的夹爪与控制器协同设计 / Agentic Gripper and Controller Co-Design

- **作者：** Uksang Yoo、Anton Kourakin、Alvin Zhu、Kaiyuan Chen、Shuangyu Xie、Cael Magner、Ken Goldberg（UC Berkeley）
- **原文：** https://arxiv.org/pdf/2612.23116v1
- **版本：** arXiv:2612.23116v1，2026-12-14，7 页预印本。
- **项目页：** https://agentic-design.github.io/
- **核对范围：** v1 摘要及 §I–VIII，含目标式 (1)、虚功式 (2)、图 1–4、仿真对照、真实机器人演示与局限；全文末尾是参考文献，无附录。交叉核对项目页的干燥桌面真机演示说明及 Berkeley 官方工具包的开放范围。
- **通读：** 已完成

## 一手证据与边界

- 固定机械臂、单执行器平行夹爪基座和传感器。设计输出是一对可配合执行的夹爪机构与技能图，并非给现有夹爪单独调参数。
- 图 4a 是六类仿真任务每类 40 个留出初始位置，每小时成功次数含失败耗时；论文把更完整的 H1–H3 比较留待后续。图 4b 是有限元反馈前后应力，不是实测寿命。
- [项目页](https://agentic-design.github.io/)明确真机是在干燥桌面测试源自水槽任务的机构；不要把仿真工况写成真实水下试验。
- [Berkeley Agentic Robotics Toolkit 官方 README](https://github.com/BerkeleyAutomation/Berkeley-Agentic-Robotics-Toolkit#hardware-design)明确 AGCCD 实现尚未公开、工具包无对应目录；公开的项目演示和依赖项目不等于可复现的协同设计源码。
