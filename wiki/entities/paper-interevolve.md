---
type: entity
project_id: paper-interevolve
tags: [paper, humanoid, locomotion, loco-manipulation]
status: complete
updated: 2026-12-18
arxiv: "2610.02196"
project: https://sirui-xu.github.io/InterEvolve/
code: https://github.com/mykmlinzhuo/InterEvolve
summary: "InterEvolve 在并行仿真中编辑、调参并验证阶段式奖励，用冻结的物体感知控制器完成新任务，保存通过验证的程序供复用。"
original: ../../sources/papers/interevolve-arxiv-2610-02196.md
sources:
  - ../../sources/papers/interevolve-arxiv-2610-02196.md
  - ../../sources/papers/last500-20261212-rank-359.md
  - ../../sources/blogs/frontier_humanoid_quadruped_2026_09_28_10_02.md
related:
  - ../tasks/locomotion.md
  - ../tasks/loco-manipulation.md
  - ../overview/frontier-humanoid-quadruped-2026-09-28-10-02.md
---

# InterEvolve：人形移动操作奖励程序的测试时演化 | Test-Time Evolution of Reward Programs for Humanoid Loco-Manipulation

## 一句话定义

遇到新任务不重训 G1 的身体控制器，而是在仿真中用实测反馈改写奖励程序，再把验过的程序交给同一个冻结控制器。

## 英文缩写速查

| 缩写 | 英文全称 | 本文的作用 |
| --- | --- | --- |
| FB | Forward–Backward | 让预训练行为模型将新奖励转成运动策略 |
| CMA-ES | Covariance Matrix Adaptation Evolution Strategy | 优化奖励程序的连续常数 |
| HOI | Human–Object Interaction | 提供控制器预训练的身体与物体交互覆盖 |

## 为什么重要

“怎么动”与“做到什么才算完成”可以分别维护。新任务所需的接触方式、阶段和停止条件写在程序里，动作仍由已经训练过的身体策略产生。搜索会消耗仿真时间与 LLM token，“不重训”不等于没有适配开销。

## 核心机制

```mermaid
flowchart LR
    A["任务文本、场景和固定验证条件"] --> B["智能体提出分阶段奖励和切换条件"]
    K["已验证奖励程序库"] --> B
    B --> C["CMA-ES 校准连续参数"]
    C --> D["冻结控制器在并行仿真中执行"]
    D --> E["固定验证器返回完成度和失败证据"]
    E --> B
    E --> F["保存通过验证的奖励程序"]
    F --> K
```

训练期先得到物体感知的 FB 控制器；测试时改的是奖励程序和对应行为目标，而不是模型参数。验证标准在候选之间固定，避免提案通过修改评卷标准得分。动作合成和任务搜索完成之后才做真机迁移。

## 实验与评测

| 场景 | v2 原文 |
| --- | --- |
| 八类目标任务（表 2） | 仿真成功率 86.5%，固定的智能体程序加数值校准 34.6%；计算 2.1 与 0.6 GPU 时，不能视为相同预算 |
| 复合任务（表 5） | 同为三轮搜索，完整库的搬移、堆叠、搬放再踢分别 8/10、4/10、5/10；无库为 0/10、0/10、1/10 |
| 六箱排列（图 3b） | 单次仿真连做 12 个阶段，六箱端点都在目标格 11 cm 以内；不是六箱实机成功率 |
| G1（图 4 与作者项目页） | 论文示范两种从仿真迁移的任务：推箱与踢箱，机载 RGB-D 经 FoundationPose 得到物体位姿。项目页另有不同起点搬运；连续追踢片段明确使用外部动捕，不能算纯机载感知 |

## 与其他工作对比

论文表 2 的固定程序加 CMA-ES 只能调数字；InterEvolve 还能改阶段、目标和转移条件。相比直接复用技能库，表 5 的提升也依赖重新搜索，不代表按名字检索一个程序就能跨物体部署。

## 结论

最有价值的是把任务适配放到可检查、可复用的程序里，而不是把 LLM 放进机器人关节控制环。

- 分开记控制器预训练、仿真搜索和真机执行成本。
- 区分机载物体位姿估计与外部动捕条件。
- 按相同验证器、场景和试验预算比较搜索方法。

## 工程实践

先用[移动操作](../tasks/loco-manipulation.md)拆解任务阶段，再用[移动能力](../tasks/locomotion.md)检查支撑和姿态条件。发布版提供最小推理、奖励搜索和 HOI 训练；模型/数据需接受访问条款，源码仓库标 CC BY-NC 4.0，Sim2Sim 与真机部署仍标 Coming soon。奖励搜索能运行生成的 Python；仓库的静态检查不是隔离环境。本文只做静态源码核对。

### 源码运行时序

```mermaid
sequenceDiagram
    participant C as self_evolve.py
    participant S as evolve/search.py
    participant E as evolve/evaluator.py
    participant R as 并行仿真子进程
    C->>S: 解析任务和验证条件后开启搜索
    loop 候选和预算未耗尽
        S->>E: 提交候选奖励结构
        E->>R: 写入结构和评分条件，启动评估
        R-->>E: 写出调参与验证结果
        E-->>S: 读取结果并排名
    end
    S-->>C: 输出优胜程序与搜索记录
```

## 局限

分阶段奖励必须能表达任务，还需要可观测的验收条件。物体位姿感知、动捕或仿真状态的可用性改变了评估口径。现有真机演示并不证明底层能独立完成任意新动作。

## 关联页面

- [早期前沿综述](../overview/frontier-humanoid-quadruped-2026-09-28-10-02.md)：保留早期引用，本页以新核对的第一手资料为准。

## 参考来源

- [arXiv v2、作者项目页与开源仓库归档](../../sources/papers/interevolve-arxiv-2610-02196.md)。作者将项目标为 ICLR 2027；未查到可独立核验的官方录用决定。

## 继续阅读

- 看 [论文表 2–5](https://arxiv.org/pdf/2610.02196v2)，再对照 [公开评估入口](https://github.com/mykmlinzhuo/InterEvolve/blob/c214b1447554ae6ecec8490d656726082c098df7/evolve/evaluator.py) 的验证结果如何返回。
