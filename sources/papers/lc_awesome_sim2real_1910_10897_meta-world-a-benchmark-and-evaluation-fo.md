# Meta-World: A Benchmark and Evaluation for Multi-Task and Meta Reinforcement Learning

> 来源归档（LongchaoDa AwesomeSim2Real 策展索引级）

- **列表：** [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real)
- **分组：** Robotics Environments
- **编号：** 096/139
- **入库日期：** 2026-09-18
- **arXiv：** 1910.10897
- **出处：** CoRL
- **论文：** <https://arxiv.org/abs/1910.10897>
- **代码：** 未在清单中标注
- **Highlights（清单）：** LongchaoDa AwesomeSim2Real 收录；分组 Robotics Environments。 本页为策展索引级节点，细节以原文为准。
- **沉淀到 wiki：** [`wiki/entities/paper-as-1910-10897-meta-world-a-benchmark-and-evaluation-for-multi.md`](../../wiki/entities/paper-as-1910-10897-meta-world-a-benchmark-and-evaluation-for-multi.md)

---

- **核对范围：** 2026-12-08，通读 arXiv:1910.10897v2 正文及附录 A–E，含 50 个任务、学习曲线、基线配置、奖励和成功判据。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-as-1910-10897-meta-world-a-benchmark-and-evaluation-for-multi.md`](../../wiki/entities/paper-as-1910-10897-meta-world-a-benchmark-and-evaluation-for-multi.md)
- 列表实体：[`wiki/entities/awesome-sim2real.md`](../../wiki/entities/awesome-sim2real.md)

## 本批核对

- **机制**　Meta-World 让 Sawyer 在同一动作接口完成 50 项仿真操作。MT 对已知任务共同训练，ML 留任务或实例做适应。附录把距离容差、夹爪包络和 Hamacher 积用于稠密奖励，另立任务成功条件。
- **评测**　Table 1 按十个种子报告任务平均最高成功率；MT-SAC 的 MT10 与 MT50 分别为 68.3% 与 38.5%，MT-PPO 的 MT50 为 35.4%。单任务三种子验证中 SAC 在全部 50 项取得非零成功。
- **适用范围**　不同任务用不同二值阈值，如抽屉开启 0.03 m、关闭 0.055 m，训练奖励不可直接替代成功。单任务验证与 MT/ML 主协议分开。

- [论文页面](https://arxiv.org/abs/1910.10897v2)
- [论文 PDF](https://arxiv.org/pdf/1910.10897v2)
