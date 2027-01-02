---
type: entity
project_id: coevodagger
tags: [paper, robot-learning, pku, uc-berkeley]
status: complete
updated: 2027-01-02
arxiv: "2612.13474"
original:
  - ../../sources/papers/coevodagger.md
sources:
  - ../../sources/papers/coevodagger.md
related:
  - ../methods/dagger.md
  - ../methods/teacher-student-dagger-training.md
summary: "§III 以可还原探索树试验多个局部修复。"
authors:
  - "Hangtian Hu"
  - "Zhekai Wang"
  - "Hongcheng Wang"
  - "Yan Shen"
  - "Shutian Zheng"
  - "Jiafeng Xu"
  - "Xiaoqi Li"
  - "Nuowei Han"
  - "Shui Jie"
  - "Ruihai Wu"
  - "Hao Dong"
---

# 机器人操作的自改进智能体 DAgger 框架 / CoEvoDAgger: A Self-Improving Agentic DAgger Framework for Robot Manipulation

> 署名核对（2027-01-02）：[arXiv:2612.13474v1 作者元数据](https://arxiv.org/abs/2612.13474v1)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

§III 以可还原探索树试验多个局部修复。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| DAgger | Dataset Aggregation | 汇总策略实际访问状态上的纠错记录 |
| VLA | Vision-Language-Action | 视觉语言动作策略或实验对照 |
| SR | Success Rate | 任务达成比例，区别于过程或归一化分数 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 北京大学、QYRO、加州大学伯克利分校 |
| 论文 | arXiv:2612.13474v1 |

## 核心原理

§III 以可还原探索树试验多个局部修复。学生回接后若停滞或撤销修复则回滚；成功与失败程序形成对照，沉淀可复用技能，学生用兼顾原任务表现的训练方案更新。仿真回滚不等于硬件能撤销接触。

```mermaid
flowchart LR
  N0["策略运行并侦测失败"] --> N1
  N1["保存可还原的仿真状态"] --> N2
  N2["教师分支试修并验证"] --> N3
  N3["尝试短交还与失败时回滚"] --> N4
  N4["纠正成功轨迹更新技能与学生"]
```

## 源码运行时序图

**不适用。** 未核实作者公开实现，可参考论文方法及实验协议。

## 工程实践

未核实作者公开实现，可参考论文方法及实验协议。

## 评测

表 V 在实体 G2 上只控制右臂，每策略每任务 10 次：抽屉全流程 20% 对共同训练基线 0%，叠碗虽然抓取 50% 对 30%，两者完整稳定叠放都为 0%。分别报阶段与端到端成功，保留留出布局与原任务评测。

## 对比与消融

用同一仿真快照对照整段接管与局部交还；学生保留集表现和教师修复率应独立报。叠碗的抓取提升不能证明任务完成。

## 局限与风险

结果只覆盖原文的机器、任务与评测条件；本次收录不构成独立复验。

## 结论

复现时先对齐 **策略运行并侦测失败** 的输入条件，再对照原文结果。

- 单独记录 **尝试短交还与失败时回滚** 的效果，不以模块指标替代端到端结果。
- 保留论文基线、样本数与试验设置，分开报告成功率和其他分数。
- 公开内容以本页所列版本为准，不用演示或发布承诺替代实现。

## 关联页面

- [DAgger（Dataset Aggregation）](../methods/dagger.md)
- [Teacher-Student 与 DAgger 训练](../methods/teacher-student-dagger-training.md)

## 参考来源

- [coevodagger · papers](../../sources/papers/coevodagger.md)

## 推荐继续阅读

- [CoEvoDAgger: A Self-Improving Agentic DAgger Framework for Robot Manipulation](https://arxiv.org/abs/2612.13474v1)
