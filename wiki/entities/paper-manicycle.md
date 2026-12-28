---
type: entity
status: complete
project_id: paper-manicycle
arxiv: "2612.30834"
venue: arXiv
project: https://manicycle.github.io/
code: https://github.com/ManiCycle/manicycle
updated: 2026-12-28
tags: [paper, robotics, manipulation, tsinghua]
summary: "从试验记录找首次偏离，再选择补采示范、局部权重编辑或修正执行接口。"
sources:
  - ../../sources/papers/manicycle_arxiv_2612_30834.md
  - ../../sources/sites/manicycle.md
  - ../../sources/repos/manicycle.md
original:
  - ../../sources/papers/manicycle_arxiv_2612_30834.md
  - ../../sources/sites/manicycle.md
  - ../../sources/repos/manicycle.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - paper-execworld.md
---

# ManiCycle：从执行失败到定向示范与策略权重修补｜ManiCycle: Closing the Loop on Policy Self-Improvement with Weight Editing

[论文（arXiv v1）](https://arxiv.org/abs/2612.30834v1) · [项目主页](https://manicycle.github.io/) · [GitHub 代码](https://github.com/ManiCycle/manicycle)

## 一句话定义

从试验记录找首次偏离，再选择补采示范、局部权重编辑或修正执行接口。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| ACT | Action Chunking with Transformers | 学习动作块 |
| DAgger | Dataset Aggregation | 从策略访问状态补充教师监督 |
| WSP | Weight-Space Programming | 直接编辑策略权重 |

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 机构 | 清华大学 |
| 作者 | Guangqi Jiang、Guanxing Qu、Ningyue Wang、Mengyu Chen、Jia Jia、Huazhe Xu、Xueyan Zou |
| 原文 | [arXiv:2612.30834v1](https://arxiv.org/html/2612.30834v1) |

## 为什么重要

固定的随机补采可能浪费真实工位时间；而可重复的夹爪输出错误，也不一定需要重训整个策略。

## 核心原理

教师代码和重置代码分开验证；独立任务判定排除失败轨迹，ACT 从 RGB、本体姿态及夹爪状态预测绝对目标。每轮保留冻结的父检查点，把失败和相近成功配对，定位首次可观测偏离；缺覆盖时补采教师示范，命令偏差可试改动作头并用记录回放检查。

### 流程总览

```mermaid
flowchart TD
  N0["任务与重置条件"]
  N1["教师代码通过验证"]
  N2["收集成功示范并训练 ACT"]
  N3["记录闭环试验与故障"]
  N4["补采示范或局部权重编辑"]
  N5["配对验证并保留父检查点"]
  N0 --> N1 --> N2 --> N3 --> N4 --> N5
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant C as collect_demos
    participant T as train_act
    participant E as evaluate_act
    participant A as ACT 与 ChunkCursor
    participant S as LIBERO
    participant W as run_wsp
    C->>S: 教师动作与重置
    C->>T: 通过验收的示范
    T->>E: 模型权重与归一化统计
    loop 固定起点闭环试验
        E->>A: 适时提交图像与关节状态
        A-->>E: 动作块解归一化与当前步目标
        E->>S: env.step
        S-->>E: 观测、实发动作与任务判定
    end
    E->>W: 失败和保护轨迹的特征与动作记录
    W-->>E: 候选权重与离线验证结果
    E->>S: 相同起点重跑父模型与候选模型
```

公开 LIBERO 入口默认每 4 个环境步重新推理；游标每环境步取动作。20 Hz 仿真控制对应默认 5 Hz 查询，不是测得的 GPU 推理吞吐或真机电机频率。WSP 拟合需要指定动作行及失败/保护记录，不应把参考流程当成自动配置任意工位。

## 工程实践

先记录检查点、开始状态、拟下发动作、实际动作及结果。同一起点配对测试，把新修好的案例和新增回退分别统计。回放输出改善仍需独立的新起点闭环检验。

## 实验与评测

17 个 LIBERO 任务共 372 个留出起点，初始 ACT（R1）64.52%（240/372），一次更新 R2 79.57%（296/372），二次更新 R3 84.68%（315/372）。随机补采对照 74.19%（276/372）。开发起点用于诊断及选检查点，测试起点冻结后评估；第二轮净增加 19 次成功（恢复 22 次、回退 3 次）。

| 真机条件（每组 13 次配对试验） | 更新前 | 更新后 | 更新方式 |
|---|---:|---:|---|
| xArm 双臂杯子交接 | 2/13（15.4%） | 10/13（76.9%） | 权重编辑 |
| xArm 单臂放碗 | 9/13（69.2%） | 11/13（84.6%） | 权重编辑 |
| SO-101 硬币插槽，20 条示范 | 0/13 | 5/13（38.5%） | 权重编辑 |
| SO-101 硬币插槽，40 条示范 | 7/13（53.8%） | 12/13（92.3%） | 权重编辑 |
| SO-101 硬币插槽，60 条示范 | 12/13（92.3%） | 13/13（100%） | 对原始示范中的 9 条微调后编辑 |

论文 §V 将 20/40/60 条示范明确用于硬币插槽，不应将 20 条条件移植到杯子交接。LIBERO 两轮更新允许定向示范微调、权重编辑或组合，并非全部免微调；ACT 属于模仿学习，不能把结果理解为强化学习训练效率。数字为作者报告，未独立复现。

## 与随机补采基线对比

在 LIBERO 留出起点评估中，随机起点补采的成功率为 74.19%，ManiCycle 两轮后为 84.68%。这组结果比较的是补采和修补流程的总体效果，局部权重编辑的贡献应单独核对。

## 结论

从试验记录找首次偏离，再选择补采示范、局部权重编辑或修正执行接口。

- 区分新位姿缺示范与固定动作偏差，两者不是同一个训练问题。
- 更新前冻结父权重，把记录回放和真机闭环当成两道验收。
- 按成功、恢复和回退分别计数，保留能回滚的检查点。

## 局限与风险

第二轮修复 22 个起点也引入 3 个失败；13 次真机试验不宜外推。配置任务及工位需要前置工作，硬币滑落案例有人取回，不能理解为所有试验全程无人干预。

[官方仓库](https://github.com/ManiCycle/manicycle)以 Apache-2.0 发布核心实现和 LIBERO、xArm、SO-101 参考流程；未发布原始示范、训练权重及工位标定参数。

## 关联页面

- 方法：[智能体操作策略](../methods/agentic-manipulation-policies.md)、[模仿学习](../methods/imitation-learning.md)
- 任务：[机器人操作](../tasks/manipulation.md)
- 对照阅读：[ExecWorld](paper-execworld.md)

## 参考来源

- [预印本一手资料归档](../../sources/papers/manicycle_arxiv_2612_30834.md)

- [官方项目页归档](../../sources/sites/manicycle.md)
- [官方源代码与入口归档](../../sources/repos/manicycle.md)

## 推荐继续阅读

- [原文 PDF（v1）](https://arxiv.org/pdf/2612.30834v1)
