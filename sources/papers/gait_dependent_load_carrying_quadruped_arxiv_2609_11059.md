# Gait-Dependent Load Carrying（arXiv:2609.11059）

- **核对范围：** [arXiv 2609.11059v2 PDF](https://arxiv.org/pdf/2609.11059v2)，共 12 页；核对正文 §1–5、相关图、表及参考文献。
- **通读：** 已完成

> 来源归档（ingest）

- **标题：** 采用被动机构负载运输时步态对四足运动的影响
- **英文标题：** Gait-Dependent Effects on Quadruped Locomotion for Load-Carrying using Passive Mechanisms
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.11059>
- **PDF：** <https://arxiv.org/pdf/2609.11059>
- **开源：** 截至入库日 **未见** 官方仓库（步骤 2.5：项目页/arXiv 未给出可运行代码链接）。
- **入库日期：** 2026-09-14
- **策展索引：** [wechat_shenlan_weekly_humanoid_quadruped_2026-09-14.md](../blogs/wechat_shenlan_weekly_humanoid_quadruped_2026-09-14.md)

## 核心论文摘录

### 1) 步态-负载-刚度-阻尼设计图

- 系统映射被动背负参数。
- **对 wiki 的映射：** [../../wiki/entities/paper-gait-dependent-load-carrying-quadruped.md](../../wiki/entities/paper-gait-dependent-load-carrying-quadruped.md)

### 2) 爬行 vs 小跑

- 爬行 ZMP 裕度大；小跑动态激励强。
- **对 wiki 的映射：** [../../wiki/entities/paper-gait-dependent-load-carrying-quadruped.md](../../wiki/entities/paper-gait-dependent-load-carrying-quadruped.md)

### 3) 被动机构负载

- 无主动配重，靠机构吸振。
- **对 wiki 的映射：** [../../wiki/entities/paper-gait-dependent-load-carrying-quadruped.md](../../wiki/entities/paper-gait-dependent-load-carrying-quadruped.md)

## 步骤 2.5 开源核查

- 已检索 arXiv 摘要与常见项目页关键词（GitHub/code）；**未发现**可运行官方实现。
- 若后续发布代码，应同步 `sources/repos/` 与本 wiki 页「工程实践」与「源码运行时序图」。

## 当前提炼状态

- [x] 公众号周更 ingest 映射
- [x] wiki 实体页

## 复核补记 · 2026-12-12

- 试验矩阵是四步态 × 四载荷 × 两组臂阻尼刚度 × 三次重复，全部平地仿真。Trot 对角支撑退化为两点，不纳入对支撑多边形 ZMP 裕度的直接比较。
- 沿用相同 MPC，检查步态—质量—被动臂匹配，不将 0.05 m 近边界阈值当成绝对失稳线。只比较两组被动参数，未得连续最优值，也未上机验证。
- 对 wiki 的映射：[正文](../../wiki/entities/paper-gait-dependent-load-carrying-quadruped.md)。
