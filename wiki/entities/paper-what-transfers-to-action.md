---
type: entity
project_id: what-transfers-to-action
arxiv: "2612.05699"
title: "What Transfers to Action: Linking VLM Capabilities to VLA Performance｜哪些视觉语言能力能迁移到动作"
tags: [paper, benchmark, manipulation, vla, vlm]
status: complete
updated: 2026-12-09
original:
  - ../../sources/papers/what-transfers-to-action.md
related:
  - ../methods/vla.md
  - ../methods/star-vla.md
  - ../tasks/manipulation.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
sources:
  - ../../sources/papers/what-transfers-to-action.md
summary: "用 11,376 道操作问答评测 VLM，再按统一配方训练五种骨干的 VLA；用相关性与反事实干预区分『能预测下游成绩』和『中间表示能直接影响动作』。"
---

# What Transfers to Action: Linking VLM Capabilities to VLA Performance｜哪些视觉语言能力能迁移到动作

## 一句话定义

VLM-VLA 用操作相关的视觉问答筛查骨干，并以真实的仿真闭环回合和反事实激活替换，检验哪些表示在适配成策略后仍影响动作。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
|---|---|---|
| VLM | Vision-Language Model | 视觉语言骨干 |
| VLA | Vision-Language-Action | 由视觉、语言到动作的策略 |
| VQA | Visual Question Answering | 视觉问答，这里用选择题评分 |
| MV / MVS | Multi-View / Multi-View Sequential | 同一时刻多视角 / 多视角加历史 |

## 为什么重要

为[视觉语言动作策略](../methods/vla.md)选骨干时，通用问答成绩不能替代[机器人操作](../tasks/manipulation.md)闭环指标；这项研究把两边的任务、输入和对照条件明确分开。

## 核心机制

1. VLM-VLA-Bench 的 11,376 道题来自 AgiBotWorld、DROID、RoboTwin 2.0、ViFailback，覆盖空间、语义理解、规划与进度/失败判断。按单视角、多视角、多视角时序切分并评估 12 个 VLM。
2. 用 [StarVLA](../methods/star-vla.md) PI-v3 按统一配方适配五种骨干，每种训练 MV 和 MVS 两套；MV 给三路同步画面，MVS 另含前 1 秒、前 0.5 秒两帧组。
3. 分开报告跨骨干相关与同策略干预：交换目标位置或指令角色，替换单层投影器的反事实激活，再比较动作沿供体方向偏移的幅度。

```mermaid
flowchart LR
  D["四类机器人数据源"] --> Q["分视角和能力的 VQA"]
  Q --> B["12 个 VLM 问答得分"]
  B --> C["五个配对骨干相关分析"]
  P["统一 PI-v3 训练"] --> R["RoboTwin 50 任务闭环"]
  R --> C
  P --> I["反事实投影器激活替换"]
  I --> A["衡量动作偏移而非任务成功"]
```

## 工程实践

- 先用与实际策略相同的摄像头和时间输入筛底座，再预算后续仿真/实机闭环。论文主实验未给策略输入本体状态，不能把它等同于含关节状态的部署方案。
- 作者 [Hugging Face 文件](https://huggingface.co/VLM-VLA/VLM-VLA/tree/a85786a0b6cb13f9060a785329de4bcb2eb15393) 已列 2 份问答归档和 MV、MVS 各 5 个检查点；未核实论文专属训练与反事实分析源码，未实测下载或推理。

### 源码运行时序图

**不适用**：已核对 arXiv:2612.05699 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 实验与评测

同一配置下每个策略以 45 万次更新的检查点评估 50 项随机化任务，每任务 100 回合。MV 策略与匹配 MV 问答的 Pearson r=0.845，与单视角问答为 0.693；MVS 策略与匹配问答为 0.694。MVS 的五个骨干闭环成绩均提高，但这一点不等于 VLM 时序能力充分迁移。位置与指令角色两组干预各选 16 对；第 28 层的单投影器替换分别恢复 23.69%、23.83% 的供体方向动作差异。

## 与其他工作对比

通用问答基准只观察输出答案，本工作增加输入匹配、下游策略统一训练和对投影器的局部干预。相比只按开放数据规模比较机器人策略，本工作对选型提供可诊断但有条件的信号。

## 结论

操作相关、输入匹配的问答可以做 VLA 骨干筛查；动作干预提供不同于相关性的表示证据。两者都不能代替具体任务的闭环验收。

## 局限与风险

相关分析只有五个骨干；模型代际、体量、动作头容量与训练预算会共同影响成功率。干预只纳入问答正确且策略朝向目标的场景对，约 24% 是动作投影差异，不是闭环成功率提升。闭环策略评测为 RoboTwin 仿真；问答有真机来源不等于策略做过真机闭环。

## 关联页面

- [VLA](../methods/vla.md) · [StarVLA](../methods/star-vla.md) · [机器人操作](../tasks/manipulation.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：对齐操作 VQA 筛查与 RoboTwin 闭环评测的选型闭环。

## 参考来源

- [论文固定版本、评测与发布情况](../../sources/papers/what-transfers-to-action.md)

## 推荐继续阅读

- [正文表 3/4 与附录 6–9](https://arxiv.org/html/2612.05699v1)
