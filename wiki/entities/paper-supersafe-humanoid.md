---
type: entity
project_id: supersafe-humanoid
arxiv: "2612.22962"
project: https://supersafe-humanoid.github.io/
code: https://github.com/HybridRobotics/supersafe
tags: [paper, whole-body-control]
status: complete
updated: 2026-12-29
original:
  - ../../sources/papers/supersafe-humanoid-arxiv-2612-22962.md
sources:
  - ../../sources/papers/supersafe-humanoid-arxiv-2612-22962.md
  - ../../sources/repos/supersafe.md
  - ../../sources/sites/supersafe.md
related:
  - ../methods/safe-rl.md
  - ./paper-supermimic.md
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/loco-manipulation.md
summary: "训练把跟踪任务和障碍约束写入预算条件优化，并由有特权状态的教师给预算目标；部署学生只读部分观测。候选安全集预测是否存在可行预算，不是电机级保护器。"
---

# 用约束强化学习训练人形安全跟踪 | SuperSafe: Safe Humanoid Whole-Body Control via Constrained Reinforcement Learning

[论文](https://arxiv.org/abs/2612.22962) · [项目页](https://supersafe-humanoid.github.io/) · [官方代码](https://github.com/HybridRobotics/supersafe)

## 一句话定义

训练把跟踪任务和障碍约束写入预算条件优化，并由有特权状态的教师给预算目标；部署学生只读部分观测。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RL | Reinforcement Learning | 强化学习 |
| EF-BPTT | Epigraph-Form Backpropagation Through Time | 上图形式时序反传 |
| CBF | Control Barrier Function | 控制屏障函数 |
| OCP | Optimal Control Problem | 最优控制问题 |
| ONNX | Open Neural Network Exchange | 网络交换格式 |

## 为什么重要

只看跟踪误差会忽略避障需求，只看避障也可能牺牲参考动作。

## 核心机制

将折扣跟踪成本 J 与最坏安全约束 H 分开。内层固定预算 z 最小化 max(H,J-z)，使用世界模型梯度训练；外层找最小预测可行预算，把特权状态老师的预算蒸馏到部分观测学生。候选安全集依据 critic，而非已验证不变集。

训练把跟踪任务和障碍约束写入预算条件优化，并由有特权状态的教师给预算目标；部署学生只读部分观测。候选安全集预测是否存在可行预算，不是电机级保护器。

```mermaid
flowchart LR
    A["跟踪参考与障碍约束"] --> B
    B["在可微世界模型内训练预算条件策略"] --> C
    C["从部分观测估计预算"] --> D
    D["执行跟踪与避障"]
```

## 实验与评测

§VI：G1 用 40 段 LAFAN1 训练，测试仿真及真机避障。仿真候选集内仍有 8.53%（球）与 12.04%（地面杆）碰撞，集外为 59.44% 与 60.16%；不是零失效。表II多动作仿真避障率88.8/90.6%，ResSafe37.0/4.2%；表IV的覆盖率是成功避障中集合内开始的比例，97.2 vs21.4%，集合内碰撞6.14 vs3.22%，整体8.54 vs47.29%。不能用集合内较低碰撞率替代覆盖率与整体安全指标。

## 与其他工作对比

与 ResSafe 的冻结跟踪器外叠残差相比，这里直接优化约束下的跟踪策略。候选集合受模型误差和随机化影响，不能作为整机认证。

## 工程实践

演示里有全身动作和动态障碍，不代表公布了一个通用的「期望接触开关」。论文中的预算指可接受的跟踪误差，用来在跟踪与避障间折中；候选安全集是模型估计，不能替代现场保护。

分别记录跟踪、避障与候选安全集内的失效，不能拿总平均覆盖最坏工况。

## 开源与部署接口（2026-12-29 更新）

发布仓库 Apache-2.0，包含训练、蒸馏、评测与ONNX导出；Python3.13及固定SuperMimic/mjlab版本。公开部署配置为16个原地动作，区别于论文40动作仿真设置；没有找到直接下载的权重或ONNX，也不包含机器人SDK运行程序。LAFAN1是CC BY-NC-ND 4.0。

```mermaid
sequenceDiagram
 participant H as Host state interface
 participant Z as Budget student
 participant A as Tracking policy
 participant C as Independent control safety
 H->>Z: Partial observations
 Z->>A: Estimated budget
 H->>A: Current observation and reference
 A-->>C: Joint reference and budget
 C-->>H: Execution status
```

导出图的基础obs为10×93本体历史+640参考（1570维），另有时间索引、外部障碍观测与有效标志，原地配置额外初始点与躯干有效标志。动作29维、50Hz参考索引；底层PD循环由独立控制器负责。源码中失去障碍或躯干观测时会令z=0继续仅跟踪，不是失效保护或急停。真实部署仍须独立安全边界和有效反馈。未运行模型、ONNX或机器人；代码安全价值采用折扣约束与终止处理，不能直接把理论未折扣H视为实现的严格证书。

## 局限

试验障碍模型和传感条件有限；候选集合有非零碰撞，不能取代外部保护。

## 结论

训练把跟踪任务和障碍约束写入预算条件优化，并由有特权状态的教师给预算目标；部署学生只读部分观测。

## 推荐继续阅读

复查§III–V理论与表III–IV安全集分母；阅读当前部署契约。区分数据、算法、评测协议和可复现材料，不将作者数字视为本地实测。

## 关联页面

- [方法入口](../methods/whole-body-motion-tracking.md)
- [应用与验证](../tasks/loco-manipulation.md)
- [约束强化学习](../methods/safe-rl.md)
- [SuperMimic](paper-supermimic.md)

## 参考来源

- [一手原文](https://arxiv.org/html/2612.22962v1) · [作者项目页](https://supersafe-humanoid.github.io/)
- [核查归档](../../sources/papers/supersafe-humanoid-arxiv-2612-22962.md)

- [新源码核对](../../sources/repos/supersafe.md)
- [官方演示](../../sources/sites/supersafe.md)
