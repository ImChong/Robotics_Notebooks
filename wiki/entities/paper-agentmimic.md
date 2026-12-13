---
type: entity
project_id: agentmimic
arxiv: "2612.12289"
project: https://agentmimic.github.io/
code: https://github.com/jasoon-chen/AgentMimic
tags: [paper, humanoid, whole-body-control, cross-embodiment, motion-tracking]
status: complete
updated: 2026-12-13
original:
  - ../../sources/papers/agentmimic_arxiv_2612_12289.md
sources:
  - ../../sources/papers/agentmimic_arxiv_2612_12289.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/humanoid-locomotion.md
  - ./paper-any2any-cross-embodiment-wbt.md
  - ./paper-trace-humanoid-transfer.md
  - ../queries/cross-embodiment-transfer-strategy.md
summary: "用分工的语言模型智能体与配对仿真验证，对预训练全身跟踪器做结构化权重编辑，免梯度后训练迁移到新机体。"
---

# AgentMimic：用智能体编辑权重实现人形全身控制跨具身迁移 | AgentMimic: Cross-Embodiment Transfer for Humanoid Whole-Body Control with Agentic Weight Editing

Jason Chen、Toan Nguyen、Yue Wang、Daniel Seita（南加州大学）。[arXiv v1](https://arxiv.org/abs/2612.12289v1) 于 2026-12-08 提交。

## 一句话定义

拿到一份训练好的全身跟踪器后，让智能体提出可以被仿真否证的失效假设，并直接编辑网络权重、插入映射层或调整关节增益，而不是在目标机上做梯度后训练。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| WBC | Whole-Body Control | 跟踪参考动作并生成多个关节目标的全身控制器 |
| PD | Proportional-Derivative | 执行网络关节目标的比例–微分闭环 |
| LLM | Large Language Model | 在开发阶段分析、试验和编辑权重的语言模型 |

## 为什么重要

迁移失败未必全是随机动力学差异。例如，髋关节轴差异同时影响输入的关节历史和输出的关节目标，只改输出可能不够。结构化编辑把这类问题变成可单独验证的工程假设。

## 核心机制

网络智能体确定可改的层，研究智能体在仿真中比较小扰动，编辑智能体把证据变成层插入、缩放或偏置，仿真到真机智能体在匹配的随机物理和控制延迟条件下比较候选与当前版本。论文 Fig. 4 的 H2 SONIC 发布版修改了 7.1% 的原有权重，另含新层和腿部 PD 修改。

```mermaid
flowchart LR
    A["源权重与两种机体"] --> B["定位可修改接口"]
    B --> C["仿真检验失效假设"]
    C --> D["应用结构化权重编辑"]
    D --> E["配对随机化与延迟复测"]
    E -->|无收益| C
    E -->|接受| F["目标机跟踪器"]
```

## 实验与评测

- 主试验以 190 条 LaFAN1 / AMASS 动作为编辑集，在 67,953 条留出动作上做 MuJoCo 测试（名义与随机物理）。Table 2 的 H2 归一化跟踪回报为 **0.795**，同一论文协议下 TRACE 为 **0.758**、Any2Any 为 **0.503**、直接迁移 SONIC 为 **0.162**。这是归一化回报，不是成功率；跌倒后的剩余时步记零。
- §V-C/Fig. 3 仅在真机 H2 部署作者的编辑版 SONIC，基线只跑仿真。R1 和 Booster T1 展示是仿真；不能把 H2 仿真对照的优势当成真机胜率。

## 与对照方法对比

同一 H2 仿真计分下，单智能体基线回报为 0.687，四角色版本为 0.795。与前述低秩训练基线不同，四角色版本的目标机仿真用于验证编辑，不用于梯度更新；不据此推断新机体上的普遍排序。

## 源码运行时序图

静态阅读 [官方 MIT 仓库固定版本](https://github.com/jasoon-chen/AgentMimic/tree/b2baf96a0524dbcc39cce464fffa33aabe3d5c28) 的 [脚本](https://github.com/jasoon-chen/AgentMimic/blob/b2baf96a0524dbcc39cce464fffa33aabe3d5c28/scripts/build_h2_policy.py) 和 [发布配方](https://github.com/jasoon-chen/AgentMimic/blob/b2baf96a0524dbcc39cce464fffa33aabe3d5c28/agentmimic/edits/h2_release.py)。这是权重构建时序，不是机载控制循环。

```mermaid
sequenceDiagram
    participant C as build_h2_policy.py
    participant A as 机体与 SONIC 资产
    participant R as H2 固定编辑配方
    participant O as 输出目录
    C->>A: 编译 G1 和 H2 模型并加载两个 ONNX 权重
    A-->>C: 两种模型与源权重
    C->>R: 创建 TransferContext 并按顺序应用发布编辑
    R-->>C: 修改后权重与目标机 PD 配置
    C->>O: 写 h2_policy.npz 和 h2_gains.json
```

## 工程实践与局限

免梯度不等于零数据、零计算或任意机体零样本：编辑仍依赖参考动作、仿真试验、智能体推理和源模型资产。仓库有四角色提示和固定编辑构建脚本；不把它描述成一键复现全部智能体搜索或真机验证。本次未运行模型、仿真或机器人。

## 结论

这条路径适用于可读取源权重、可在仿真中逐项复验的迁移任务；与低秩后训练的差异不在是否要做目标机验证，而在是否用目标机梯度更新。

## 关联页面

- [全身动作跟踪](../methods/whole-body-motion-tracking.md)：参考轨迹与底层跟踪控制的接口。
- [人形机器人移动](../tasks/humanoid-locomotion.md)：区分稳定跟踪与导航、任务成功。

- [Any2Any](./paper-any2any-cross-embodiment-wbt.md)：对齐后用 LoRA 适配目标动力学。
- [TRACE](./paper-trace-humanoid-transfer.md)：用编码器蒸馏和两阶段低秩 RL 适配 H2。
- [跨具身迁移选型](../queries/cross-embodiment-transfer-strategy.md)：按可用模型、仿真和训练预算选路线。

## 参考来源

- [论文原文归档](../../sources/papers/agentmimic_arxiv_2612_12289.md) · [作者项目页](https://agentmimic.github.io/) · [官方代码](https://github.com/jasoon-chen/AgentMimic)。

## 推荐继续阅读

先看原文 Fig. 4 的编辑位置，再用附录 VIII-C 的计分定义读 Table 2，最后核对公开构建脚本的边界。
