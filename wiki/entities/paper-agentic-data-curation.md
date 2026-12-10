---
type: entity
project_id: agentic-data-curation
title: "Agentic Data Curation: Coding Agents Can Train Policies to Privileged-Code Success Rates | 用编码智能体改进机器人演示与策略训练"
arxiv: "2612.06252"
project: https://xinyuezhu.com/agentic-data-curation/
code: https://github.com/XinyueZhuXY/agentic-data-curation
venue: arXiv
tags: [paper, berkeley, nvidia, imitation-learning, agentic-robotics, sim2real]
status: complete
updated: 2026-12-05
summary: "编码智能体用学生策略的 rollout 失败反查仿真教师与演示，循环改写脚本、调整数据和训练，在固定任务分布内缩小师生差距。"
original:
  - ../../sources/papers/agentic_data_curation_arxiv_2612_06252.md
sources:
  - ../../sources/papers/agentic_data_curation_arxiv_2612_06252.md
  - ../../sources/repos/agentic-data-curation.md
related:
  - ../methods/imitation-learning.md
  - ../methods/embodied-agent-benchmarking.md
  - ./robosimstudio.md
---

# Agentic Data Curation: Coding Agents Can Train Policies to Privileged-Code Success Rates | 用编码智能体改进机器人演示与策略训练

## 一句话定义

不按仿真教师的成功率选演示，而由编码智能体追踪学生在哪一步失败，再修正演示生成程序、数据配比和训练设置。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| GaP | Graph-as-Policy | 把特权教师的感知与动作写成可定位的节点 |
| BC | Behavior Cloning | 从示范监督学习策略 |
| ACT | Action Chunking with Transformers | 按块预测动作的学生架构之一 |
| VLA | Vision-Language-Action | 将视觉和语言等输入映射成动作 |

## 为什么重要

教师能读仿真物体真值和接触，部署的学生只能读规定的观测。教师即使几乎总能成功，也可能依赖摄像头看不见的分支，或留下难以模仿的停顿、互相冲突的策略和无恢复轨迹。UC Berkeley 与 NVIDIA 团队把目标从「老师会不会做」换成「学生跟着这种演示能不能学会」。

## 核心机制

1. 编码智能体写或改 GaP 教师；采集成功演示，必要时添加能展示恢复的扰动，再用固定学生架构学习。架构和任务成功判定不变，但数据大小、训练步数、检查点和每次执行的动作步数可变。
2. 用开发场景 rollout 做节点对齐，把偏离位置、遮挡和不同动作分支转成可检查的诊断。例：MimicGen Coffee 减少停顿、统一抓取腕角规则并缩短执行动作块；不是仅把更多同分布样本塞给同一 recipe。
3. 按预算反复训练、复评；少量提交到留出场景，报告选中的检查点。单任务最多 3 次提交，多任务套件最多 5 次。不应把同一套留出场景当完全不参与选择的独立最终测试。

```mermaid
flowchart LR
    A["GaP 特权教师读取仿真真值"] --> B["生成并整理演示"]
    B --> C["固定架构训练学生策略"]
    C --> D["开发闭环 rollout"]
    D --> E["按教师节点对齐失败"]
    E --> F["调整教师、数据或训练"]
    F --> B
    C --> G["限次数留出评分与选取策略"]
```

## 源码运行时序图

以下结合 `XinyueZhuXY/agentic-data-curation @ fb81d72`（`agent/driver/drive.sh`、`agent/controller/ctl.py` 与 `agent/controller/autoeval.py`）整理编排与控制调用链：

```mermaid
sequenceDiagram
    participant D as 驱动
    participant A as 编码智能体
    participant C as 作业控制器
    participant S as 仿真与训练
    D->>A: 唤醒并提供作业和预算状态
    A->>C: 提交采集、训练或开发评测
    C->>S: 调度任务
    S-->>C: 演示、检查点或评测记录
    C-->>D: 任务完成
    D->>A: 恢复会话
    A->>A: 按节点分析并修订候选
    A->>C: 在预算内提交检查点
    C-->>A: 返回留出成功指标
```

## 评测与对比

| 设置 | 作者结果 | 口径 |
|---|---|---|
| 11 项单任务 | 初版学生 31.4% → 最终学生 98.0%；初版教师 99.1% | 学生每任务 200 留出场景，教师 500；论文所报 34.5% 比较列中有两项用初版学生代填，并非 11 项都使用公开基准数据 |
| 多任务 | SmolVLA 33.4% → 93.6%；π0.5 82.8% → 96.8% | 分别为 LIBERO-Long 10 项与 RoboTwin 2.0 五项；初版与最终数据对照，每任务 50 场景 |

[论文表 2–3](https://arxiv.org/html/2612.06252v1#S4)在同一五任务汇总中另列 π0.5 **公开基准数据 47.6%**、**初版教师程序数据 82.8%**、**最终代码生成数据 96.8%**，以及有特权状态的教师程序 **99.5%**。47.6% 不是初版教师数据成绩；整个差值也不能当成严格只改数据的消融。
| 两项真机任务 | 插盘 20/20、将胶带放入抽屉 19/20 | 从对应任务的随机化数字孪生迁移；无真机示范或微调，不能当作 25 项任务的部署成绩 |

## 工程实践

优先复评公开的 MimicGen Coffee 最终 ACT，再决定是否复跑整条自动整理闭环。作者复评报告该检查点为 197/200；记下仿真器版本、检查点、动作块执行步数和场景清单。若要判断哪种编辑有效，固定开发场景和训练预算，分别改变数据、训练步数和重规划间隔，另预留一组不返回试验分数的测试场景。

代码、初版／最终演示和检查点有公开入口；下载前核对具体设置和许可。两项 RoboSimStudio 演示的相机图像没有托管；不能把只有状态与动作的记录视为开箱即用的视觉训练集。

## 局限与风险

固定任务分布，不验证陌生物体、布局或环境；每任务仅做一次完整智能体改进来估计收益。教师改写、样本规模及训练时间都可能贡献结果。GPU 和等待时间须与 API 成本分开。此收录未运行代理、训练、仿真或真机。

## 结论

这项工作证明在作者评测设定下，能执行任务的教师和能教会学生的教师是两回事；优先从学生失败定位要采什么数据，而非只追求教师成功次数。

## 关联页面

- [模仿学习](../methods/imitation-learning.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [RoboSimStudio](./robosimstudio.md)

## 参考来源

- [论文全文与附录归档](../../sources/papers/agentic_data_curation_arxiv_2612_06252.md)
- [官方代码、复评及权重／演示归档](../../sources/repos/agentic-data-curation.md)

## 推荐继续阅读

- [作者项目页](https://xinyuezhu.com/agentic-data-curation/)
