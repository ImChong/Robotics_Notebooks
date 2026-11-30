# LEAP: Lean as Policy for Verifiable Robot Control

- **类型：** paper
- **作者：** Weichen Fan、Kairui Hu、Haiwen Diao、Siyuan Hu、Ziyi Wang、Ziqi Huang、Ziwei Liu
- **机构：** 南洋理工大学（NTU）S-Lab
- **发布日期：** 2026-11-26，arXiv v1，预印本
- **链接：** [摘要](https://arxiv.org/abs/2611.36564v1) · [原文 HTML](https://arxiv.org/html/2611.36564v1) · [PDF](https://arxiv.org/pdf/2611.36564v1)
- **核对范围：** 原文 §§1–7，含图 4、图 6–8 与表 1–4；核对官网演示说明及官方仓库树。没有运行机械臂、仿真或 Lean 验证器。
- **通读：** 已完成
- **许可证：** arXiv v1 论文 CC BY 4.0，不能推断代码授权。
- **对应节点：** [LEAP](../../wiki/entities/paper-leap-lean-as-policy.md)

## 证据索引

- §3–4：先从观测构建区间信念，再编译 Lean 动作族；数值搜索产生候选，区间下界或 Lean kernel 检查作用于已建模约束，并随计划绑定实际执行的命令。
- §5.2–5.3：真机 13/15，另有 30 条均衡录制轨迹的判别；LIBERO-PRO 四个 swap 套件共 200 实例，一次执行 61.5%，允许一次重规划 95.0%。
- §5.4–5.5：用规则把 AgiBot 记录的观测、任务标注和机体字段转为 Lean 目标；RoboDojo-Sim 与 RoboCasa365 分别为 73.8% 与 90.1%，比较的是公开榜单口径而非同一次重跑。
- §5.1、§6–7：杯子演示有人工设定与超出已验证范围的后续动作；证明不覆盖真实感知误差、未声明约束、检查点间运动或物理建模误差。
