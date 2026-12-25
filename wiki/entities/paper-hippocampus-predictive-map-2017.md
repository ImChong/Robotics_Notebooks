---
type: entity
project_id: hippocampus-predictive-map-2017
tags: [paper, google-deepmind, princeton, harvard, neuroscience, navigation, reinforcement-learning]
status: complete
updated: 2026-12-25
venue: "Nature Neuroscience 20, 1643–1653 (2017)，2018 corrigendum"
doi: "10.1038/nn.4650"
summary: "后继表示 SR 学习在既定策略下的折扣未来状态占用；将预测的访问期望与奖励分离，快速重估奖励改变后的价值。"
related:
  - ../concepts/agent-memory-and-dreaming.md
  - ../concepts/embodied-semantic-cognitive-map.md
  - ../methods/value-based-reinforcement-learning.md
  - ./paper-prefrontal-cortex-guided-activation-2001.md
  - ../methods/robot-navigation-workflow.md
sources:
  - ../../sources/papers/hippocampus-predictive-map-2017.md
original:
  - ../../sources/papers/hippocampus-predictive-map-2017.md
---

# The hippocampus as a predictive map（2017）

## 一句话定义

后继表示 SR 学习在既定策略下的折扣未来状态占用；将预测的访问期望与奖励分离，快速重估奖励改变后的价值。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SR | Successor Representation | 后继状态折扣访问期望 |
| TD | Temporal Difference | 观察状态转移后在线更新 |
| MDP | Markov Decision Process | 马尔可夫决策过程 |
| MEC | Medial Entorhinal Cortex | 内侧内嗅皮层 |

## 为什么重要

导航地图可表达可达性、策略依赖的访问概率而不仅是欧氏距离，回答从此出发预计经过哪些状态。

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Kimberly L. Stachenfeld、Matthew M. Botvinick、Samuel J. Gershman |
| 机构 | 谷歌 DeepMind、普林斯顿大学、伦敦大学学院 Gatsby 计算神经科学中心、哈佛大学 |
| 发表 | Nature Neuroscience 20, 1643–1653 (2017)，2018 corrigendum |
| 原文 | [正式入口](https://doi.org/10.1038/nn.4650) · [可读全文](https://gershmanlab.com/pubs/Stachenfeld17.pdf) |

## 核心机制

- 对固定策略 π，$M_\pi(s,s')=E_\pi[\sum_{t\ge0}\gamma^t\mathbf1(s_t=s')\mid s_0=s]$，$V_\pi=M_\pi R$。已知转移矩阵时 $M=(I-\gamma T_\pi)^{-1}$（更正后的 Eq.7）。
- 在线 TD 更新观测起点的对应行：$M(s_t,:)=M(s_t,:)+\alpha(e_{s_t}+\gamma M(s_{t+1},:)-M(s_t,:))$；默认模拟学习率0.1，初始化单位阵。
- 行向量为当前状态的未来占用；列向量用于表现被编码状态的感受野。谱分解用于拓扑平滑、找瓶颈子目标；随机游走下与转移矩阵及图拉普拉斯谱的关系有适用条件。在相同可对角化 T 的前提下，不同折扣共享特征向量，而特征值为 1/(1−γλ_i)（从更正后 Eq.7 推出）；作者补充 Eq.13 尾项书写不等价，不能照抄为特征值。

### 流程总览

```mermaid
flowchart LR
  X["状态和策略转移"] --> M["学习折扣后继矩阵 M"]
  R["独立奖励向量 R"] --> V["价值重估 V"]
  M --> V
  M --> E["谱分解和子目标"]
  V --> P["策略评估或规划"]
  E --> P
  P -.-> X
```

## 实验与评测结果

图1 在动力学不变时切换奖励位置，以矩阵乘积快速重估价值。图2 一维定向运动下的 place field 向运动反方向扩展；墙和障碍改变场形。正文及 Online Methods 对照已有海马/网格细胞观察、非空间抽象状态与拓扑影响。作者提出 SR 为候选解释，未报告新采集动物、人或机器人实验。图3 的近/远障碍场形数据来自 Alvernhe 等已有生理研究（P<0.001），作者虚拟近/远状态各8；图4 抽象图中 50 个群内、150 个群间状态对；图6 几何仿真120个特征向量，图7 发夹迷宫100个，图8 双房间64个。补充 S1 和 S16 比较随机游走与固定最优策略下的奖励迁移，S12 为谱降噪/长时尺度近似，S13 的瓶颈为拓扑切分。

## 与其他工作对比

纯 model-free 值函数不直接分离状态预测与奖励；完整 model-based 规划可在新策略/转移条件下重算，SR 的固定策略依赖是代价。障碍或策略改变时 M 可能失效；即使仅改变奖励，若最优策略因此改变，新价值先基于旧策略，仍需后续策略改善。不同于度量/语义地图或 JEPA 潜表示预测。

## 源码运行时序图

**不适用**：尚未取得论文作者维护的可运行原始代码，不臆造模块时序。

## 工程实践

三状态确定性链示例：s0→s1→吸收态s2，γ=0.9，s0 对三个状态的折扣访问期望为 [1,0.9,8.1]；改奖励向量即可重算 V，但若封住 s1→s2 则需更新 M。实际机器人保留 SLAM 和避障器，另测占用预测与奖励重估。

## 局限与风险

Online Methods 声明 MATLAB 代码 https://github.com/kstach01/predictive-hc；当前 git clone 要求认证，网页不可达，未取得官方代码或运行入口。已读作者34页补充（Sections1–8，Figs S1–S19）。不可填已验证 code 字段或虚构时序。

## 结论

**快速适应成立于奖励变化而状态转移/策略预测仍有效的条件。**

1. 分清矩阵行、列与奖励。
2. 分开测试改奖励和改动力学。
3. 类脑解释不证明现代具身系统实现了同一神经机制。

## 关联页面

- [Agent 记忆与巩固](../concepts/agent-memory-and-dreaming.md)
- [具身语义认知地图](../concepts/embodied-semantic-cognitive-map.md)
- [值函数强化学习](../methods/value-based-reinforcement-learning.md)
- [前额叶引导激活](./paper-prefrontal-cortex-guided-activation-2001.md)

- [机器人导航流程：对照可达图和策略状态转移](../methods/robot-navigation-workflow.md)

## 参考来源

- [原始资料归档](../../sources/papers/hippocampus-predictive-map-2017.md)

## 推荐继续阅读

- [正式论文入口](https://doi.org/10.1038/nn.4650)
- [作者34页补充资料](https://gershmanlab.com/pubs/Stachenfeld17_SM.pdf)
- [Author Correction](https://doi.org/10.1038/s41593-018-0133-1)
- [论文声明的未能访问源码地址](https://github.com/kstach01/predictive-hc)
