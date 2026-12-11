---
type: entity
project_id: robopser
tags: [paper, dexterous-hand, sim2real, reinforcement-learning]
status: complete
updated: 2026-12-10
arxiv: "2611.41908"
project: "https://robopser.pages.dev/"
summary: "将真机失败诊断、学习式接触补偿仿真和真机残差强化学习串起来，逐步校正高动态指间换位。"
original: ../../sources/papers/robopser_arxiv_2611_41908.md
sources:
  - ../../sources/papers/robopser_arxiv_2611_41908.md
related:
  - ../methods/residual-policy-learning.md
  - ../methods/sim2real-transfer-workflow.md
  - ../tasks/manipulation.md
  - ./paper-dexmimicanything.md
---

# RoboPSer：通过引导式模型与策略精修实现可靠转笔 | Reliable and Diverse Robotic Pen Spinning via Guided Model-to-Policy Refinement

## 一句话定义

将真机失败诊断、学习式接触补偿仿真和真机残差强化学习串起来，逐步校正高动态指间换位。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| CMA-ES | Covariance Matrix Adaptation Evolution Strategy | 搜索低维修正原语 |
| SAC | Soft Actor-Critic | 真机残差策略优化 |
| RL | Reinforcement Learning | 仿真与硬件策略的迭代更新 |

## 为什么重要

离线人工与粗物理先定位失败接触，真机低维搜索获得可用轨迹；用这些数据拟合共享逐接触补偿，改进仿真训练，再用时序潜变量上的残差强化学习优化真实执行。

## 核心机制与流程

```mermaid
flowchart LR
    A["失败回放和人工诊断"]
    B["小空间真机搜索"]
    C["学习接触补偿并重训"]
    D["真机潜变量残差精修"]
    A --> B --> C --> D
```

## 工程实践

先用空手回放隔离执行器延迟，再看接触建立、释放和指槽转换；训练、单轮成功与无复位持续运行应分开记录。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 实验与评测

十项名义任务在两种手平台上直接迁移为 0%，完整流程平均 98%、各项至少 90%，每任务 50 次单回合评估（图 2、附录 S2）；连续旋转的中断前累计角度是另一组实验。

### 项目页演示怎么读

- [项目页](https://robopser.pages.dev/)把名义任务、长时间旋转、零样本换物体、额外真机适配和人为扰动分开展示。LEAP 手掌向下的四指传递为 48/50；长时间旋转的 30+ 分钟、268π 弧度是另一项超出常规转笔的持续实验，不是所有任务的平均时长。
- 交互可视化展示实测与目标手部姿态以及物体初始位姿分布。掌心向上的 Triangle Pass 展示 59 条、Pass V-R 展示 93 条记录；这些展示数不是论文每任务 50 次的正式评估分母。
- 零样本展示包含形状、摩擦和顺应性变化，不能用代表影片代替成功率。追加真机适配按 v2 表 S24 记 250–500 条训练 rollout；项目页该节标题写 200–500，不混用两个口径。

## 与其他工作对比

[对照：DexMimicAnything](paper-dexmimicanything.md)。DexMimicAnything 追求多工具共用的手内控制技能；RoboPSer 重点覆盖高动态换指时序与具体任务的真机修正。两者目标和成功标准不同。另有独立的 [ADEPT](paper-adept-dexterity.md)，用通用物体重定位策略预训练再后训练，不是 RoboPSer 的另一版本。

## 结论

当直接迁移没有成功样本时，先用小范围真机修正获取关键接触轨迹，再逐步移交给模型学习，比分不清失败接触时盲试更可诊断。

## 局限与风险

训练显式利用真机交互和人工引导，不是纯零样本迁移。动作捕捉和装置条件限制外推；项目页 Code 按钮标记待发布，未验证训练代码、权重或完整数据包；交互可视化与所引用的手 SDK 均不等同于研究完整发布。

## 关联页面

- [残差策略学习](../methods/residual-policy-learning.md)
- [仿真到真机流程](../methods/sim2real-transfer-workflow.md)
- [机器人操作](../tasks/manipulation.md)

## 参考来源

- [原文与核对归档](../../sources/papers/robopser_arxiv_2611_41908.md)
- [arXiv 摘要](https://arxiv.org/abs/2611.41908v2) · [PDF](https://arxiv.org/pdf/2611.41908v2) · [原文 HTML](https://arxiv.org/html/2611.41908v2) · [项目主页](https://robopser.pages.dev/)

项目页顶部 arXiv 按钮当前指向 ADEPT（2608.19182），不是 RoboPSer。核对原文请使用上方作者匹配的 RoboPSer v2（2611.41908）。

## 推荐继续阅读

- [DexMimicAnything](paper-dexmimicanything.md)
