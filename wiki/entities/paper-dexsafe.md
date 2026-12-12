---
type: entity
project_id: dexsafe
tags: [paper, manipulation, dexterous-manipulation, reinforcement-learning, sim2real, safety, berkeley]
status: complete
updated: 2026-12-12
arxiv: "2610.37652"
project: https://ian-chuang.github.io/dexsafe/
summary: "DexSafe 在仿真训练 LEAP 手内位姿到达策略，并通过可调保守度的残差安全过滤减少真机掉落。"
related:
  - ../tasks/manipulation.md
  - ../methods/in-hand-reorientation.md
original:
  - ../../sources/papers/next500-inbound-health-20261212-205.md
sources:
  - ../../sources/papers/next500-inbound-health-20261212-205.md
  - ../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-10-26_30.md
  - ../../sources/papers/dexsafe_arxiv_2610_37652.md
  - ../../sources/sites/dexsafe.md
---

# DexSafe：灵巧手位姿到达与安全过滤

## 一句话定义

**DexSafe** 在仿真训练灵巧手移动手中物体到目标位姿，并以学习式残差过滤器降低掉落风险。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RL | Reinforcement Learning | 仿真中训练任务策略 |
| DoF | Degrees of Freedom | 描述物体位置和姿态的自由度 |
| OOD | Out of Distribution | 分布外目标或扰动 |

## 为什么重要

分别记录掉落、首次掉落前时间和目标准确度。

## 流程总览

```mermaid
flowchart TD
  G[LightningGrasp 生成抓取数据集<br/>目标位姿与初始状态来源] --> A1[A1 特权教师<br/>PPO + 非对称 critic<br/>摩擦课程 + 目标课程]
  A1 --> A2[A2 在线 DAgger<br/>蒸馏为状态学生]
  A2 --> A3[A3 PPO 微调<br/>得到状态策略 π_s]
  A3 --> A4[A4 DAgger 蒸馏<br/>手腕深度图 CNN 替换物体位姿<br/>得到深度策略 π_d]
  A3 --> B1[B1 ResSafe 残差 RL<br/>冻结 π_s 训练状态过滤器 π_δ]
  B1 --> B2[B2 在线 DAgger<br/>蒸馏为深度过滤器 π_δ_d]
  A4 --> B2
  W[保守度权重 w<br/>训练时采样 U 0,2 并作为输入<br/>部署默认 0.5] --> B1
  A3 --> R[部署: 任务动作 a_nom + 残差 δ<br/>裁剪后执行]
  B1 --> R
  R --> Z[零样本迁移到真机 LEAP 手]
```

图依据：论文 §V / Fig.4（训练流程）、§V-B 式 (7)。

## 核心机制

| 项目 | 内容 |
|---|---|
| 机构 | 加州大学伯克利分校、加州大学戴维斯分校 |
| 训练 | 生成抓取数据提供多样初始状态和目标，配合自适应摩擦课程；无需人类示范 |
| 感知 | 特权教师蒸馏到状态学生和深度学生，真机分别使用动作捕捉或腕部深度相机 |
| 安全 | ResSafe 对任务动作施加学习式残差，保守度可调；目标是减少物体掉落 |
| 范围 | LEAP 手；项目页说明每个物体对应一个策略，并非单策略泛化到全部物体 |

## 实验与评测

真机对四个物体、六种手腕朝向执行 4,800 个未见目标，共 13.3 小时。按 2 cm 和 0.4 rad 阈值，状态策略达到 95.2%；加过滤器后达到 91.5%，掉落从 16 次降至 4 次。该结果针对状态策略和所测配置，不能直接推广到深度策略或任意物体。项目页展示深度策略在刀和酒杯上的结果明显更困难。

## 与其他工作对比

- **对 [ResSafe](./paper-ressafe.md)：** 两者都采用「名义 / 任务策略 + 学习式残差安全修正」结构；ResSafe 面向 G1 人形的极端平衡与随机载荷，DexSafe 将其用于 LEAP 灵巧手手内位姿到达，以减少物体掉落为目标。
- **对 [手内重定向](../methods/in-hand-reorientation.md) 常规路线：** 一般手内重定向工作主要优化到达成功率；DexSafe 额外把掉落风险作为可调保守度的独立维度，并报告过滤器带来的到达率与掉落次数权衡（95.2%→91.5%，掉落 16→4 次，限所测状态策略配置）。

## 结论

任务策略与安全过滤分开训练，可在目标成功率和掉落风险之间调节。

1. 复现先核对每物体独立策略与目标阈值。
2. 动捕与深度输入的评测结果应分开报告。
3. 安全过滤降低掉落但会牺牲部分到达率，需按应用调整保守度。

## 源码运行时序图

**不适用：** 2026-10-29 项目页标注代码待发布；已有浏览器演示，训练及部署源码入口尚未列出。

## 局限与工程实践

系统辨识对零样本迁移有作用；结果基于四个物体，无法据此断言泛化到所有物体。相机遮挡、动态干扰和手腕姿态均需在目标任务上重新评估。

### 原文核对：证据与适用边界

表 II 每行汇总六种腕朝向各 50 个连续目标，即 300 个；精确与粗略目标使用不同姿态阈值。

该条件下的防掉落效果不是一般人机协作安全验证。

## 关联页面

- [操作任务](../tasks/manipulation.md)
- [手内重定向](../methods/in-hand-reorientation.md)

## 参考来源

- [固定版原文核对](../../sources/papers/next500-inbound-health-20261212-205.md)

- [论文归档](../../sources/papers/dexsafe_arxiv_2610_37652.md)
- [项目页归档](../../sources/sites/dexsafe.md)
- [arXiv PDF](https://arxiv.org/pdf/2610.37652)：已通读方法部分（实验与附录以略读为准）：§I 引言、§III 问题定义、§V-A 位姿到达策略、§V-B 残差安全过滤器、Fig.4

## 推荐继续阅读

- [项目演示与实验表格](https://ian-chuang.github.io/dexsafe/)
