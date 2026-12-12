# 孤独症教育 NAO 规划（arXiv:2610.27162）

> 来源归档（paper）

- **标题：** Visual Task Modeling and Automated Planning for Humanoid Robots in Education of Individuals with Autism Spectrum Disorder
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.27162>
- **PDF：** <https://arxiv.org/pdf/2610.27162>
- **作者：** Lada Kudláčková
- **arXiv 评论栏：** 6 pages, presented at conference AICCONF 2026 in Prague, Czech Republic

- **入库日期：** 2026-10-26
- **一句话说明：** 面向孤独症教育人形机器人的视觉任务建模与自动规划。

## 开源状态

- arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布）（2026-10-26，仅核对 arXiv 摘要页）

## 核心摘录

1. **策展来源：** [【10.19-10.23前沿论文动态】人形／四足39篇](../blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-19_23.md)
2. **周报所述问题：** 教育机器人需要仅根据教具外观理解任务目标，并规划可向学生演示的操作步骤。
3. **周报所述创新点：** 使用视觉大模型把 Shoebox Task 照片转换为 PDDL 问题，再自动生成计划；NAO 可据此演示下一步、发出语音提示并检测操作失败。
4. **arXiv 摘要（英文节选）：** In robot-assisted education, a robot must understand how to complete a task in order to effectively guide a student through it. We present a novel method that enables a semi-autonomous, camera-equipped robot to recognise the task goal and plan actions to achieve it. Our work focuses on Shoebox Tasks, an activity commonly used in the education of individuals with Autism Spectrum Disorder (ASD).

**对 wiki 的映射**

- [paper-autism-education-humanoid-visual-task-planning](../../wiki/entities/paper-autism-education-humanoid-visual-task-planning.md)

## 官方原文核对

- **固定原文：** <https://arxiv.org/pdf/2610.27162v1>
- **核对范围：** §II–V 的视觉状态、PDDL 求解、NAO 演示、表 I–II 和状态更新测试。
- **通读：** 已完成

六种盒式配对任务各 10 次，4o 的各任务均时 8.5–12.0 s、GPT-5 为 40.7–86.4 s；4o 在形状角数任务十次把六边形写成五边形，名称准确性要另测。
