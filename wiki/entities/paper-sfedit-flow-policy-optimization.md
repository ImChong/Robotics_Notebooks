---
type: entity
project_id: sfedit-flow-policy-optimization
tags: [paper, robotics, manipulation]
status: complete
updated: 2026-12-20
arxiv: "2612.29330"
summary: "用同一个近端动作编辑器统一流策略的取样偏好、实际执行和 critic 自举。"
project: https://wkguo.github.io/SFEdit/
code: https://github.com/wkguo/SFEdit_sim
original: ../../sources/papers/paper-sfedit-flow-policy-optimization.md
sources:
  - ../../sources/papers/paper-sfedit-flow-policy-optimization.md
related:
  - paper-otql-flow-policy-steering.md
  - ../concepts/flow-matching-embodied-policy.md
  - ../methods/residual-policy-learning.md
  - ../methods/reinforcement-learning.md
---

# SFEdit：以可引导编辑优化流策略 / Flow Policy Optimization with Steerable Editing

## 一句话定义

用同一个近端动作编辑器统一流策略的取样偏好、实际执行和 critic 自举。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| QAM | Q-learning with Adjoint Matching | 基于伴随匹配的 Q 学习 |
| iQAM | Integrating-factor QAM | 以积分因子离散伴随递推 |
| VJP | Vector–Jacobian Product | 向量与雅可比乘积 |

## 为什么重要

生成容易修好的动作比只保留眼下高 Q 的动作更符合部署时实际执行的策略。

## 核心原理

流策略从噪声生成候选动作，却不是按候选的当前 Q 值偏好取样：先评估经有限位移编辑后能取得的价值，再扣移动代价。理论用 Wasserstein 平滑 KL 分解为重加权与近端传输；实际近端解用有限迭代。位移提供 actor 终端伴随量，同一映射还能用于执行动作和 Bellman 自举。iQAM 改写伴随递推的离散方式，旨在改善少步积分表现，不等于免掉部署近端编辑（§3–4）。

```mermaid
flowchart LR
  A[流策略生成候选] --> B[依据价值与位移代价编辑]
  B --> C[执行并写入回放]
  B --> D[自举与伴随更新]
```

## 实验对比与复现边界

- OGBench：50 项任务、10 个域，在线对照由每个任务共享的弱 QAM 锚点开始，另有独立离线到在线协议（附录 D/E）。
- 附录 F：Franka FR3 两项操作，冻结的教师是用 100 条遥操示范微调的 π₀.₅；在线训练的是读取教师特征和本体反馈的 8.63M 流学生等组件，不是把 π₀.₅ 解冻。末端目标＋二值夹爪 10 Hz，10 步动作块执行前 8 步。45 分钟预算不含 5000 步预热，最终策略每个随机初态协议评 30 回合。
- OGBench 表 6 汇总 50 项任务，每任务五个种子，在线交互预算为 500k 步。SFEdit 平均成功率为 87.6%，QAM 为 80.7%。
- 真机螺丝分拣成功率从 28.9% 升至 84.4%，叠盘从 17.8% 升至 51.1%。三次运行的误差条与 QAM 有重叠。

理论假设固定 critic 和精确求解；学习到的价值峰可能被包络扩大，编辑距离惩罚不是安全约束。新颜色导致的语义选错未必能由动作编辑修好。

### 源码运行时序图

只描述已静态核对的仿真路径，见 [main.py](https://github.com/wkguo/SFEdit_sim/blob/c56686116220cddf0122eccb46ae4bcae4134087/main.py)、[sfedit_qam.py](https://github.com/wkguo/SFEdit_sim/blob/c56686116220cddf0122eccb46ae4bcae4134087/agents/sfedit_qam.py)。

```mermaid
sequenceDiagram
  participant Main as main.py
  participant PolicyAgent as SFEditQAMAgent
  participant Env as OGBench Env
  Main->>PolicyAgent: sample_actions
  PolicyAgent->>PolicyAgent: Sample anchor and optionally apply proximal edit
  PolicyAgent-->>Main: Action chunk
  Main->>Env: Step using buffered actions
  Env-->>Main: Observation and reward
```

## 结论

SFEdit 的核心是按修正后的价值训练生成器。

- 对比在线优化方法时，让同一任务的各方法从相同的 QAM 检查点开始。
- 真机对比按任务报告多次运行的波动，并注明预热步数和随后用于训练的时间。
- 定理的改进只对固定 critic 与精确求解成立；有限步编辑和距离惩罚不是安全保证。

## 工程实践

从相同初始检查点跑 Critic、终端损失与 transport 消融；同时记录每块调用开销。

## 局限

critic 有偏或近端求解未收敛时，固定 critic 定理不能当成学习回报或安全承诺。

## 相关页面

- [paper-otql-flow-policy-steering](paper-otql-flow-policy-steering.md)
- [flow-matching-embodied-policy](../concepts/flow-matching-embodied-policy.md)
- [residual-policy-learning](../methods/residual-policy-learning.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)

## 参考来源与推荐继续阅读

- [论文原文（arXiv v1）](https://arxiv.org/abs/2612.29330v1)
- [来源与核对范围](../../sources/papers/paper-sfedit-flow-policy-optimization.md)

## 关联页面

- [纵深路线](../../roadmap/depth-imitation-learning.md)
