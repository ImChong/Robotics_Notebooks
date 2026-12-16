---
type: entity
project_id: dsgn
tags:
  - paper
  - navigation
  - mobile-robot
status: complete
updated: 2026-12-15
arxiv: "2610.34084"
code: https://github.com/zuozysama/DSGN
related:
  - ../tasks/locomotion.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../overview/embodied-station-2026-10-28-59-papers-technology-map.md
sources:
  - ../../sources/papers/dsgn_arxiv_2610_34084.md
  - ../../sources/repos/dsgn.md
  - ../../sources/blogs/wechat_embodied_station_59_papers_human_video_to_robot_experience_2026-10-28.md
summary: "DSGN（arXiv:2610.34084）：将区域巡查和目标围堵分别编码，再以情境门控协调分散覆盖与聚拢包围的切换。"
original:
  - ../../sources/papers/dsgn_arxiv_2610_34084.md
---

# DSGN（arXiv:2610.34084）

**DSGN**（*DSGN: A Dual-Stream Gated Network for Scalable Simultaneous Surveillance and Containment*，[arXiv:2610.34084](https://arxiv.org/abs/2610.34084)，[代码](https://github.com/zuozysama/DSGN)）来自 [具身智能小站 2026-10-28 盘点](../../sources/blogs/wechat_embodied_station_59_papers_human_video_to_robot_experience_2026-10-28.md)，属「导航、无人机与群体」组。

## 一句话定义

**将区域巡查和目标围堵分别编码，再以情境门控协调分散覆盖与聚拢包围的切换。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| DSGN | Dual-Stream Gated Network | 双流编码与门控的模型 |
| SSC | Simultaneous Surveillance and Containment | 仿真中区域巡查与目标约束联合任务 |
| IQN | Implicit Quantile Network | 分布式价值学习基线 |
| SR | Success Rate | 按指定任务与无碰撞条件统计完成比例 |

## 为什么重要

区域覆盖和局部协作的要求不同。双流网络允许用单独的标签类别观察任务切换，并检验规模变化时每一项任务会如何退化。

## 核心机制

```mermaid
flowchart LR
  obs["局部仿真观测"] --> s["区域覆盖编码"]
  obs --> c["目标关系编码"]
  s --> g["情境条件下的向量门控"]
  c --> g
  g --> p["共享决策输出"]
  p --> env["仿真反馈与任务指标"]
```

区域流汇集覆盖相关信息，目标流汇集目标和邻接关系。门控以可见性状态的 Beta 先验作正则项。作者对同一仿真任务保持网络输出接口一致，逐项消融先验和门控形状。

## 评测与指标

- §IV 采用九套规模和密度组合。固定密度组随机器人数量调整地图，限制密度变化对规模比较的干扰。
- 主比较每配置用 5 个种子，每种子 40 次随机起点试验。报告严格完成率、碰撞比例和阶段性耗时，时间统计注明所需的完成条件。
- 作者观察到向量门控与先验有利于联合任务和切回区域巡查。这是同一模拟器上的外推实验。

## 与其他工作对比

- **vs 单流分布式价值基线（IQN 等）**：单流编码难以同时表征「分散覆盖」与「聚拢围堵」两类冲突目标；DSGN 将区域巡查与目标围堵分别编码，再由情境向量门控动态协调切换。
- **vs 无门控 / 无 Beta 先验消融变体**：在保持同一仿真接口与动作空间的前提下，作者逐项消融可见性状态的 Beta 先验与门控形式，验证其对联合任务完成率及切回巡查阶段的作用。

## 结论

DSGN 以分开的两条任务表示和共享门控研究多机器人覆盖与局部协作的冲突。

- 横比时控制移动实体密度、预算、种子和无碰撞条件。
- 分开读无条件完成率与已完成试验内的耗时。
- 验证新动作空间或三维场景需要重新评估，论文未报告实体机器人实测。

## 源码运行时序图

以下为 [公开仓库固定提交](../../sources/repos/dsgn.md) 中的模拟评测入口。

```mermaid
sequenceDiagram
  participant U as 评测者
  participant R as run_experiment.py
  participant E as MarineEnv
  participant A as load_agent_factory
  U->>R: 选择模拟规模与比较模型
  R->>R: main_experiment_process 读取试验配置
  R->>E: 初始化环境
  R->>A: 创建候选代理并查找权重
  R->>E: run_experiment 执行试验
  E-->>R: 场景反馈及回合结果
  R-->>U: 输出指标文件
```

## 工程实践与局限

评测时核对权重是否加载成功，默认随机权重分支不能复现论文指标。实验是同一模拟器、二维场地及离散高层动作，后续连续控制和重复目标场景仍需验证。

## 关联页面

- [locomotion](../tasks/locomotion.md)
- [sim2real](../concepts/sim2real.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)
- [embodied-station-2026-10-28-59-papers-technology-map](../overview/embodied-station-2026-10-28-59-papers-technology-map.md)

## 参考来源

- [dsgn_arxiv_2610_34084.md](../../sources/papers/dsgn_arxiv_2610_34084.md)
- [wechat_embodied_station_59_papers_human_video_to_robot_experience_2026-10-28.md](../../sources/blogs/wechat_embodied_station_59_papers_human_video_to_robot_experience_2026-10-28.md)
- [arXiv:2610.34084](https://arxiv.org/abs/2610.34084)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.34084)
- [https://github.com/zuozysama/DSGN](https://github.com/zuozysama/DSGN)
