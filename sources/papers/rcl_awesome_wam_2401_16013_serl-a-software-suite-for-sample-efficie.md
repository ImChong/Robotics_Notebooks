# SERL: A Software Suite for Sample-Efficient Robotic Reinforcement Learning

> 来源归档（RCL Awesome World-Action Models · ``docs/PAPERS.md`` / ``data/papers.json``）

- **列表：** [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- **PAPERS.md：** <https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md>
- **分组：** Foundational work
- **编号：** 179/564
- **入库日期：** 2026-09-25
- **arXiv：** 2401.16013
- **出处：** ICRA 2024
- **提交日：** —
- **论文：** <https://ieeexplore.ieee.org/document/10610040/>
- **代码：** <https://github.com/rail-berkeley/serl>
- **项目页：** <https://serl-robot.github.io/>
- **子类 / 象限：** 动作策略基础 · 综述与技术资源 · 不适用
- **Contribution（清单）：** RCL Awesome WAM 清单收录（Foundational work）；细节以原文 PDF / 项目页为准。
- **沉淀到 wiki：** [`wiki/entities/paper-rcl-2401-16013-serl-a-software-suite-for-sample-efficient-robot.md`](../../wiki/entities/paper-rcl-2401-16013-serl-a-software-suite-for-sample-efficient-robot.md)

---

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-rcl-2401-16013-serl-a-software-suite-for-sample-efficient-robot.md`](../../wiki/entities/paper-rcl-2401-16013-serl-a-software-suite-for-sample-efficient-robot.md)
- 列表实体：[`wiki/entities/paper-rcl-wam-robot-learning-control-survey.md`](../../wiki/entities/paper-rcl-wam-robot-learning-control-survey.md)

## 原文复核（2026-12-07）

- **通读：** 已完成
- **原文版本：** [arXiv:2401.16013v4 PDF](https://arxiv.org/pdf/2401.16013v4)（14 页）
- **方法、实验和局限：** 方法与实现章节将真机 actor 和 learner 解耦；RLPD 将示范与在线经验写入不同 replay，再以视觉编码、分类奖励和前向/反向策略覆盖近似可逆任务。表 1 的 PCB 插入为 20 条示范、20 分钟训练及 100% 成功，在设备/初始位姿扰动设定内成立；图 6 为每项 100 次试验结果，不代表跨任务泛化。结论明确提醒分类奖励与前向/反向复位不适用所有设定。
- **复核边界：** 仅核对论文报告与附录，不代表重跑了实验。
