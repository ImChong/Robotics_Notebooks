---
type: method
tags: [control, machine-learning, gaussian-process, model-based]
status: complete
updated: 2026-12-12
summary: "用高斯过程学习带预测不确定性的动力学，再据预测分布做策略优化或控制；以 PILCO 为例，后验方差不是安全保证。"
related:
  - ../overview/robot-control-paradigm-ml-driven-control.md
  - ./model-based-rl.md
  - ../formalizations/mdp.md
original:
  - ../../sources/papers/pilco-icml-2011.md
sources:
  - ../../sources/papers/pilco-icml-2011.md
  - ../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md
---

# Gaussian Process Control（高斯过程控制）

## 一句话定义

从状态与动作学习带不确定性的动力学预测，再让控制器或策略优化使用该预测；本文用 PILCO 说明一种可核对的概率模型策略搜索。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| GP | Gaussian Process | 对动力学未知函数给出后验预测 |
| PILCO | Probabilistic Inference for Learning Control | 基于概率推断的模型式策略搜索 |
| ARD | Automatic Relevance Determination | 为各输入维度学习不同的核长度尺度 |
| MPC | Model Predictive Control | 每次重算短预测时域的控制路径，与 PILCO 不同 |

## 为什么重要

只拟合下一状态均值会掩盖训练样本外的不确定性。把预测分布用于评估策略，可在有限实验预算下区分「预计能达到目标」和「预测本身缺乏依据」，但仍须独立做安全设计。

## 核心原理

PILCO 对输入（状态、动作）拟合状态增量。对确定性输入，各输出维度的 GP 条件独立；输入本身有不确定性时，不同输出可相关。策略作用后的状态与动作先近似成联合高斯，一步传播时匹配预测均值和协方差，再用链式法则计算多步期望代价对策略参数的梯度。算法 1 在更新策略后跑一轮系统、加入新数据，再拟合模型；不要求先在仿真学好再迁移到真机。

```mermaid
flowchart LR
  D["状态、动作与后续观测"] --> GP["拟合 GP 增量模型"]
  GP --> P["矩匹配传播状态分布"]
  P --> G["期望代价与策略梯度"]
  G --> R["更新策略并采集一轮"]
  R --> D
```

## 工程实践

先记录动作频率、观测单位、训练区间与实际约束，分别监测一步预测和长时域漂移。若采用实机采样，独立设置动作限幅、停止条件与回退，不把 GP 置信带当作硬约束证明。原文真实车摆只说明该装置上的 **17.5 秒交互经验**；不是墙钟训练速度、零样本能力或高维机器人安全证明。独轮车约 93% 为作者在仿真以 1,000 次测试得到的结果，不是真机成功率。

### 源码运行时序图

固定版本的作者 MATLAB 示例 `scenarios/cartPole/cartPole_learn.m` 将仿真轨迹追加到训练缓冲区，和论文真实装置的驱动不等同；本次仅静态核对。

```mermaid
sequenceDiagram
    participant C as cartPole_learn.m
    participant R as rollout 与仿真对象
    participant T as trainDynModel
    participant P as learnPolicy
    C->>R: 随机控制采集 J 条轨迹
    R-->>C: 返回状态动作与后续观测
    loop N 轮
        C->>T: 以累计数据训练状态增量 GP
        C->>P: 优化策略并计算预测轨迹代价
        C->>R: applyController 调用新策略仿真
        R-->>C: 追加下一轮拟合数据
    end
```

## 主要技术路线

- **GP + 离线长时域策略搜索**：如 PILCO，先对所学模型做多步期望代价优化，再执行已得到的反馈策略。
- **GP + 在线重规划**：把 GP 作为 [MPC](./model-predictive-control.md) 的模型或残差项，另行设计时延预算、终端条件、可行性和风险约束；这不是本文 PILCO 的运行方式。

## 局限与风险

精确 GP 的训练矩阵分解随样本数增长约为三次复杂度，并非简单由状态维数决定。矩匹配不能表达所有多峰分布；原法不追踪跨时间的模型误差相关性，可能低估不确定性。优化问题非凸，训练覆盖与代价形状会影响结果。

## 关联页面

- [MDP](../formalizations/mdp.md) · [Model-based RL](./model-based-rl.md)
- [机器学习驱动控制](../overview/robot-control-paradigm-ml-driven-control.md)

## 参考来源

- [PILCO 原文与源码核对](../../sources/papers/pilco-icml-2011.md)
- [八大控制体系中文导读](../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md)

## 推荐继续阅读

先读 §2.2 与算法 1，再用 §3 的不同装置分辨交互时长、控制目标和真实部署范围。
