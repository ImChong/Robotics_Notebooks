---
type: entity
project_id: cleo-robot-dev-agent
project: https://cleo.blog/
status: complete
updated: 2026-12-03
tags: [robot-learning, sim2real, manipulation, coding-agent, imitation-learning]
summary: "Cléo 让编程智能体在开发阶段重建仿真、生成教师示范并迭代蒸馏，让快策略而不是开发智能体留在真机控制回路。"
original: ../../sources/blogs/cleo-robot-dev-agents.md
sources:
  - ../../sources/sites/guanya-shi-agentic-sim2real-2026-12-02.md
  - ../../sources/blogs/cleo-robot-dev-agents.md
related:
  - ../methods/robot-policy-learning.md
  - ../methods/imitation-learning.md
  - ../concepts/sim2real.md
  - ../tasks/manipulation.md
  - ./paper-enpire.md
  - ./paper-real2worlds2real.md
  - ./paper-roboagentlab.md
---

# Cléo：从操作机器人到开发机器人 | From Robot-Use to Robot-Dev Agents

## 一句话定义

Cléo 把前沿编程智能体放在开发阶段：先搭建仿真和教师，再用合成示范训练学生策略，部署时由学生根据机器人观测快速出动作。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| BC | Behavior Cloning | 学生通过仿真教师示范学习 |
| DAgger | Dataset Aggregation | 用教师修正学生到达的失败状态，增补训练数据 |
| RL | Reinforcement Learning | 教师策略的一种生成方式 |
| VLA | Vision-Language-Action | 如后训练的 π0.5，从观测预测机器人动作 |

## 为什么重要

高频控制不必等待通用模型逐步推理。Cléo 把昂贵的试错前移到开发阶段，在仿真中读取特权状态、暂停和重试，再把技能交给运行成本相对稳定的策略，而不是让一个通用模型每拍直接操作。

## 核心机制

1. 从真实场景的一次观测搭环境，给教师访问仿真特权状态。按任务编写控制器或训练 RL 教师，生成大量成功轨迹。
2. 学生只读部署时能取得的机器人观测；如将 π0.5 后训练为从图像与机器人状态输出关节动作。作者还测试了输出 NAT 风格动作 token 的 Qwen 策略。
3. 仿真失败时让教师从学生访问的状态接管补数据。真机回合暴露仿真覆盖不足时再改环境，例如扩大杯子落点的分布。
4. 真机快速回路由学生控制。需要技能选择的配置仍有独立异步高层模型，这不等于系统完全没有在线推理。

```mermaid
flowchart LR
    A["实景观测与任务"] --> B["编程智能体重建仿真"]
    B --> C["特权教师与合成示范"]
    C --> D["训练观测驱动的学生"]
    D --> E["部署与真机回合"]
    D --> F["仿真中的失败状态"]
    F --> C
    E --> G["定位仿真覆盖缺口"]
    G --> B
```

## 实验与评测

- 仿真抓取中，同一直接控制模型 Astra 从 65.7% 提高到 100%，变化是是否可读仿真特权状态。作者的迭代抓取图另比较 70 次仿真和 60 次真机试验（物体不同）；V6 分别为 66/70（94.3%）和 53/60（88.3%），不能把 100% 当成 Cléo 真机成功率。
- 作者报告 RTX 5090 上最终快策略约 45 ms／次；可选高层决策在另一张 RTX 5090 上异步运行，约 140 ms／次。另有 Qwen 动作 token 方案约 83 ms／动作块，是不同配置，不是控制端到端时延。
- 空气曲棍球、颠乒乓球、插销、写字和六臂分拣叠杯是作者的真机展示。作者把自主视频按 1× 发布，慢放另标；未对所有展示任务给统一成功率或重复次数。

## 与其他工作对比

[Real2Worlds2Real](./paper-real2worlds2real.md) 重点在重建并扩展场景分布；Cléo 同时让编程智能体开发任务教师，再从仿真数据训练快策略。[ENPIRE](./paper-enpire.md) 也通过失败状态收集改进数据，但其迭代面向真机；Cléo 报告把教师接管放在仿真，并利用真机失败修订仿真覆盖。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

按技能分别测量开发数据生成、仿真与真机成功率、单次推理和端到端响应配额。验证学生没有读入只在仿真中存在的状态。对多臂共享空间，单独记录干扰、碰撞与重复试验，不用一段成功视频代替验收。

## 局限与风险

“零示范”指展示技能不使用任务特定的人类机器人示范，不意味着无预训练、无真实场景输入或所有任务均无需人类提示。绳与纸难准确模拟；系鞋带、折盒等至少需要上下文示例或指导，报告仅展示其仿真。未核实 Cléo 专用代码、权重、训练集或独立论文。

## 结论

Cléo 的关键是把通用模型的搜索能力转化为可重复执行的快策略。仿真是否覆盖真实失败模式，仍然决定这种迁移能否奏效。

## 关联页面

- [机器人策略学习](../methods/robot-policy-learning.md) · [模仿学习](../methods/imitation-learning.md) · [Sim2Real](../concepts/sim2real.md)
- [RoboAgentLab 的角色划分](./paper-roboagentlab.md)

## 参考来源

- [石冠亚对 Agentic Sim2Real 的补充说明](../../sources/sites/guanya-shi-agentic-sim2real-2026-12-02.md)：把开发期的搜索和在线的快速反馈分开，路线对照见 [Sim2Real](../concepts/sim2real.md#从在线求解到开发期搜索agentic-sim2real)。

- [团队官方技术博客、图表与任务视频](https://cleo.blog/)
- [一手资料归档](../../sources/blogs/cleo-robot-dev-agents.md)

## 推荐继续阅读

- [Real2Worlds2Real](./paper-real2worlds2real.md)：比较任务技能开发与多场景仿真生成。
