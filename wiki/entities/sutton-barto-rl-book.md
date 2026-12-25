---
type: entity
tags: [reinforcement-learning, education, textbook, theory, curated-index, awesome-physical-ai, awesome-world-action-models-rcl]
status: complete
updated: 2026-12-25
related:
  - ./richard-sutton.md
  - ../concepts/reinforcement-learning-history.md
  - ../methods/reinforcement-learning.md
  - ../formalizations/mdp.md
  - ../formalizations/bellman-equation.md
  - ../formalizations/gae.md
  - ../methods/model-based-rl.md
  - ../entities/hands-on-rl-book.md
  - ../concepts/cartpole.md
  - ../../roadmap/depth-rl-locomotion.md
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/books/sutton_barto_rl_intro_2nd_ed.md
  - ../../sources/courses/sutton_barto_rl_book_ch01_sec06_history.md
sources:
  - ../../sources/books/sutton_barto_rl_intro_2nd_ed.md
  - ../../sources/sites/incompleteideas-net-rich-sutton.md
  - ../../sources/courses/sutton_barto_rl_book_ch01_sec06_history.md
  - ../../sources/repos/pai_awesome_book_030_reinforcement-learning-an-introducti.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
  - ../../sources/papers/rcl_awesome_wam_ref_206bb9b995e39760f7d0_reinforcement-learning-an-introduction.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
summary: "Sutton & Barto《Reinforcement Learning: An Introduction》是 RL 领域标准教材；官方电子版、习题与教学材料托管于 incompleteideas.net。"
---

# Sutton & Barto RL 教材

## 一句话定义

**Reinforcement Learning: An Introduction**（Richard S. Sutton & Andrew G. Barto）是强化学习领域的**标准教材**：以 MDP 为数学框架，系统讲解动态规划、Monte Carlo、TD learning、函数逼近、策略梯度与规划等核心内容。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 教材主题：从交互中学习决策 |
| MDP | Markov Decision Process | 第 3 章有限 MDP 框架 |
| TD | Temporal-Difference Learning | 第 6–7 章 TD(0)/TD($\lambda$) 与 eligibility traces |
| MC | Monte Carlo Methods | 第 5 章基于完整 episode 的学习 |
| DP | Dynamic Programming | 第 4 章基于模型的 Bellman 备份 |

## 为什么重要

- **理论参照系**：本库 [MDP](../formalizations/mdp.md)、[Bellman Equation](../formalizations/bellman-equation.md)、[GAE](../formalizations/gae.md)、[Reinforcement Learning](../methods/reinforcement-learning.md) 的符号与叙述均与此书对齐。
- **与中文/工程教材互补**：[动手学强化学习（蘑菇书）](./hands-on-rl-book.md) 偏 PyTorch 实践；本书偏 **原理与证明脉络**；[depth-rl-locomotion](../../roadmap/depth-rl-locomotion.md) Stage 0 可与 Spinning Up 并列推荐。
- **一手版本托管**：第 2 版（2018, MIT Press）官方 PDF、errata、slides、代码解答交换均在 [incompleteideas.net/book/the-book-2nd.html](http://incompleteideas.net/book/the-book-2nd.html)。

## 版本与获取

| 版本 | 出版 | 官方页 |
|------|------|--------|
| 第 2 版 | MIT Press, 2018 | <http://incompleteideas.net/book/the-book-2nd.html> |
| 第 1 版 | MIT Press, 1998 | <http://incompleteideas.net/book/first/the-book.html> |

配套资源：全书 PDF（无页边距版）、分章 errata、slides、LaTeX 记号 `.sty`、习题官方解答（教师/自学申请）。

## 核心原理 · 章节与机器人学习的映射（选读）

| 章节主题 | 本库对应页 |
|----------|-----------|
| Ch.1 §1.6 RL 史 | [强化学习史](../concepts/reinforcement-learning-history.md)（[§1.6 HTML](http://incompleteideas.net/book/ebook/node12.html)） |
| Ch.3 有限 MDP | [MDP](../formalizations/mdp.md) |
| Ch.4 动态规划 | [Bellman Equation](../formalizations/bellman-equation.md) |
| Ch.6–7 TD 与多步自举；Ch.12 资格迹 | [GAE](../formalizations/gae.md)、[Intentional Updates](../methods/intentional-updates-streaming-rl.md) |
| Ch.9 函数逼近 | 人形 loco 中大状态空间策略网络 |
| Ch.9–10 on-policy 预测与控制；Ch.13 策略梯度 | PPO/Actor-Critic 理论背景；实验谱系见 [Cartpole](../concepts/cartpole.md) |
| Ch.8 规划与学习 | [Model-Based RL](../methods/model-based-rl.md) |

## 机制与架构图

```mermaid
flowchart TD
    Hist["Ch.1 §1.6 RL 历史 (三线汇合)"] --> MDP["Ch.3 有限 MDP 框架"]
    MDP --> DP["Ch.4 动态规划 (Bellman 备份)"]
    MDP --> MC["Ch.5 Monte Carlo (完整 Episode)"]
    MDP --> TD["Ch.6–7 TD 与多步自举；Ch.12 资格迹"]
    DP --> Approx["Ch.9–10 预测与控制；Ch.13 策略梯度"]
    MC --> Approx
    TD --> Approx
    Approx --> Plan["Ch.8 规划与学习 (Model-Based RL)"]
    Plan --> Comp["理论参照系 + 工程补完 (蘑菇书 / Spinning Up)"]
```

## 源码运行时序图

**不适用**。作者页面提供 Sutton–Barto 第 2 版教材和配套资料索引。书中算法的不同实现各有独立入口，本文的阅读路径没有一个统一运行时。

> 核对依据（2026-12-07）：<http://incompleteideas.net/book/the-book-2nd.html>。

## 常见误区或局限

- **不是工程手册**：不含 Isaac Lab / MuJoCo 部署细节；需搭配 [蘑菇书](./hands-on-rl-book.md) 或 Spinning Up。
- **函数逼近章节的 caution**：Q-learning + 线性函数逼近不 sound 等结论对深度 RL 仍有警示意义，但不能直接外推到所有神经网络设定。
- **外链 PDF 镜像**：优先使用 incompleteideas.net 官方页，避免过时 third-party 镜像。

## 工程实践

阅读时把动态规划、Monte Carlo、TD 与函数逼近分别落实到独立小实验，按教材的状态、动作和回报定义核对。

## 关联页面

- [强化学习史](../concepts/reinforcement-learning-history.md) — 第 1 章 §1.6 三线汇合叙事
- [Richard Sutton](./richard-sutton.md)
- [Reinforcement Learning](../methods/reinforcement-learning.md)
- [MDP](../formalizations/mdp.md)
- [动手学强化学习（蘑菇书）](./hands-on-rl-book.md)
- [Cartpole 问题](../concepts/cartpole.md) — 1983 ASE+ACE 实验与 `pole.c` 对应的最小任务
- [RL Locomotion 纵深路线](../../roadmap/depth-rl-locomotion.md)

## 2026-12-25 基础文献复核

MIT Press 第2版 2018，ISBN 9780262039246。作者 2020 PDF 548页，本次复核目录、§8.1、§8.2 开头、§13.1/13.2/13.5/13.8；已有 §1.1、第3章、§17.3 原文档案继续有效。Dyna 将真实与模型经验用于同一价值更新，策略梯度定理使梯度不显式要求状态分布导数，actor-critic 则通过下一状态 value 评价动作。只声称指定章节选读，不声称通读整本教材。[分章核读档案](../../sources/books/sutton_barto_rl_intro_2nd_ed.md)。

## 参考来源

- [incompleteideas.net 一手资料索引](../../sources/sites/incompleteideas-net-rich-sutton.md)
- [§1.6 History of Reinforcement Learning](../../sources/courses/sutton_barto_rl_book_ch01_sec06_history.md)
- [`sources/repos/pai_awesome_book_030_reinforcement-learning-an-introducti.md`](../../sources/repos/pai_awesome_book_030_reinforcement-learning-an-introducti.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- [`sources/papers/rcl_awesome_wam_ref_206bb9b995e39760f7d0_reinforcement-learning-an-introduction.md`](../../sources/papers/rcl_awesome_wam_ref_206bb9b995e39760f7d0_reinforcement-learning-an-introduction.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录

## 推荐继续阅读

- [Sutton & Barto 第 2 版官方页](http://incompleteideas.net/book/the-book-2nd.html)
- [Alberta RL Coursera 专项](https://www.coursera.org/specializations/reinforcement-learning) — 教材配套 MOOC
- [RL FAQ](http://incompleteideas.net/RL-FAQ.html) — Sutton 推荐的入门路径与 FAQ
- [OpenAI Spinning Up](https://spinningup.openai.com/) — 工程向补充
