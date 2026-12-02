---
type: entity
status: complete
updated: 2026-12-02
project_id: sequential-dexterity
arxiv: "2309.00987"
venue: "CoRL 2023"
project: https://sequential-dexterity.github.io/
code: https://github.com/sequential-dexterity/SeqDex
tags: [paper, dexterous-manipulation, skill-chaining, reinforcement-learning, sim2real, stanford]
original:
  - ../../sources/papers/seqdex_arxiv_2309_00987.md
sources:
  - ../../sources/papers/seqdex_arxiv_2309_00987.md
  - ../../sources/repos/sequential_dexterity_seqdex.md
related:
  - ../tasks/manipulation.md
  - ../methods/hierarchical-reinforcement-learning.md
  - ../concepts/contact-rich-manipulation.md
  - ../concepts/sim2real.md
  - ./paper-bapl-boundary-aware-policy-learning.md
summary: "Sequential Dexterity 在仿真中以双向优化串联灵巧手子策略，用下游可行性反向调整上游终态，并在执行时按当前状态选择、跳过或重试技能。"
---

# Sequential Dexterity: Chaining Dexterous Policies for Long-Horizon Manipulation | 串联灵巧策略的长程操作

## 一句话定义

Sequential Dexterity 先训练搜索、翻转、抓取、插入等技能，再让上游技能学会把物体留在下游技能接得住的状态。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PPO | Proximal Policy Optimization | 用来学习各子策略的强化学习算法 |
| MDP | Markov Decision Process | 为每个子任务定义状态、动作、奖励与初始分布 |
| OSC | Operational Space Control | 真机接近目标时使用的操作空间控制 |
| RGB-D | Red Green Blue and Depth | 真机顶视和腕部相机的观测 |

## 为什么重要

单项抓取成功只说明物体被抬起。若积木凸点偏向侧面、持物仍晃动，后续插入依然可能失败。这里优化的不只是每个技能，而是**技能之间交接的状态**。

## 核心机制

1. **前向初始化：** 将上游成功终态用作下游训练的初始分布。例如，让插入策略从抓取策略真实产生的手物状态开始，而不是随意拼一个抓姿。
2. **后向微调：** 论文的可行性函数用近 10 步观测，通过多头注意力估计下游累计奖励，不等同于 PPO 当前策略的价值头，也不是经过校准的成功概率。其分数作为辅助奖励加入上游，从靠近最终任务的技能逐步往前更新。
3. **执行切换：** 按任务链从末段往前寻找第一个超阈值技能（可行性除以阶段阈值大于 1）。可跳过不必做的阶段、退回恢复；都不满足时，从任务起点重试。

```mermaid
flowchart TD
    A["给定子任务顺序与目标"] --> B["用 PPO 前向训练各技能"]
    B --> C["上游成功终态作为下游初态"]
    C --> D["下游回报监督交接可行性"]
    D --> E["加入辅助奖励，从后往前微调"]
    E --> F["执行时从末段逆序判定"]
    F -->|"有技能过阈值"| G["切换、跳过或回退到选中技能"]
    F -->|"均不过阈值"| H["从起点重试"]
    G --> I["更新观测与任务进度"]
    H --> I
```

## 实验与评测

| 条件 | 论文结果 | 对照与边界 |
|---|---|---|
| 仿真积木，全类别（表 1） | 46% ± 3 个百分点 | 去时序 38% ± 4，T-STAR 19% ± 3；两个未见形状分别为 22%、16% |
| 仿真工具定向，全类别（表 2） | 60% ± 4 个百分点 | T-STAR 37% ± 3；只验证抓取后定向，不是实际使用工具 |
| Franka Panda + Allegro Hand 真机积木（表 3） | 两项单块 12/20、10/20；双块 5/15 | 双块基线均无成功，但样本量和各基线试验次数不同 |

## 与其他工作对比

T-STAR 在论文对照中以判别器约束终态；SeqDex 的论文方法从下游策略执行的回报学习交接分数，并将它复用于在线切换。[BAPL](./paper-bapl-boundary-aware-policy-learning.md) 也针对交接边界，但研究的是编排 Agent 何时把控制交给接触策略，不能把两者不同基准的成功率横比。

## 工程实践

- **仿真冒烟：** 作者 README 使用 Python 3.8 与 Isaac Gym Preview 3/4，在 `dexteroushandenvs/` 从 `python train_rlgames.py --task BlockAssemblyGUI --num_envs=1 --play` 加载外链权重。GUI 使用全状态、未蒸馏策略，不能当作真机学生策略。
- **训练入口：** 固定提交中的文件为 `scripts/bi_optimization.py --tasks BlockAssembly`，不是 README 的连字符文件名或单数参数。模拟评测入口为 `scripts/evaluation.py --tasks BlockAssembly`。
- **评测建议：** 除各技能成功率，记录交接后的下一技能成功率、回退次数、末步完成率；分开报告真机脚本压紧和学习策略的作用。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant U as 用户
    participant S as evaluation.py
    participant P as parse_task
    participant R as rl_games Runner
    participant E as Isaac Gym 子任务环境
    U->>S: --tasks BlockAssembly
    loop Search → Orient → GraspSim → InsertSim
        S->>P: 解析任务配置并创建环境
        P-->>S: 返回任务与向量环境
        S->>R: load / reset / run，play=True 和对应 checkpoint
        loop 当前子策略回放
            R->>E: 推理动作并步进仿真
            E-->>R: 观测、奖励与终止状态
        end
    end
```

时序对应公开的仿真评测脚本，不是论文真机的动态阶段选择。固定提交中批训练走 `TValue_Trainer` 的成功/失败分类，不能把它等同于论文里的时序回报回归。详见[仓库核对](../../sources/repos/sequential_dexterity_seqdex.md)。

## 局限与风险

任务拆分、奖励和积木顺序由事先提供，不是开放式规划。真机用顶视和腕部视觉、仿真教师到学生蒸馏与手写最终压紧，并非全流程从像素端到端学习。仓库的根 LICENSE 是 Apache-2.0，但 README 写 MIT；未核实外链权重能否下载，未运行仿真或真机。

## 结论

SeqDex 的工程启发是把技能交接当成独立可测的问题：不仅问上一技能是否结束，还问它留下的状态能否让下一技能成功。

## 关联页面

- [机器人操作](../tasks/manipulation.md)：按抓取、接触、任务阶段定位交接失败。
- [分层强化学习](../methods/hierarchical-reinforcement-learning.md)：对照技能级调度与低层策略的职责。
- [接触丰富操作](../concepts/contact-rich-manipulation.md)：理解为什么插入比抓稳多一层物理约束。
- [Sim2Real](../concepts/sim2real.md)：区分仿真教师、蒸馏策略与真机的脚本补偿。

## 参考来源

- [CoRL 2023 论文与附录](https://proceedings.mlr.press/v229/chen23e.html) · [论文归档](../../sources/papers/seqdex_arxiv_2309_00987.md)
- [项目页与演示](https://sequential-dexterity.github.io/) · [固定版本源码](https://github.com/sequential-dexterity/SeqDex/tree/df0af952a7f36276deb5c91436d31959a96fac69) · [源码归档](../../sources/repos/sequential_dexterity_seqdex.md)

## 推荐继续阅读

先读论文图 3–5 和表 1–3，再看[仓库核对](../../sources/repos/sequential_dexterity_seqdex.md)里的入口差异；随后对照 [BAPL](./paper-bapl-boundary-aware-policy-learning.md) 的接管边界。
