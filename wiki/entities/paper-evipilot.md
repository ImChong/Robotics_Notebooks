---
type: entity
project_id: evipilot
arxiv: "2612.05163"
venue: "arXiv preprint"
project: https://xpeng-robotics.github.io/EviPilot/
tags: [paper, xpeng, polyu, embodied-ai, visual-reasoning, agent-harness]
status: complete
date: 2026-12-03
updated: 2026-12-05
summary: "在固定视觉输入上用可核验问答学习如何取证、写代码和修订，部署时复用持久 Python 工作区，通过环境适配器接收动作结果和新观测。"
original:
  - ../../sources/papers/evipilot_arxiv_2612_05163.md
sources:
  - ../../sources/papers/evipilot_arxiv_2612_05163.md
  - ../../sources/sites/evipilot.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
---

# EviPilot：从静态视觉问答到证据驱动的闭环执行 / From Visual Questions to Execution: Learning Embodied Agents via Evidence-Grounded Agentic Post-Training

## 一句话定义

在固定视觉输入上用可核验问答学习如何取证、写代码和修订，部署时复用持久 Python 工作区，通过环境适配器接收动作结果和新观测。

## 英文缩写速查

| 缩写 | 英文全称 | 本文意义 |
| --- | --- | --- |
| VLM | Vision-Language Model | 从视觉与任务构造证据查询和高层动作 |
| SFT | Supervised Fine-Tuning | 从验证过的教师轨迹学习过程 |
| GRPO | Group Relative Policy Optimization | 根据同题多条轨迹的相对表现优化 |

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 作者 | Zhe Hu、Rui Jiang、Ying Chen、Zhifeng Gu、Chunyu Sun、Weizhen Li、Lei Yi、Wenwei Zhang、Jing Li、Yixiao Ge |
| 机构 | 小鹏机器人、香港理工大学 |
| 论文 | [arXiv:2612.05163v1](https://arxiv.org/abs/2612.05163v1) · [HTML](https://arxiv.org/html/2612.05163v1) · [PDF](https://arxiv.org/pdf/2612.05163v1)，2026-12-03 |
| 开放状态 | 官方项目页公开论文和录制轨迹；GitHub、Hugging Face 均标注 Coming soon，尚无核实可运行训练源码或权重。 |

## 为什么重要

训练时没有环境动作演示，但模型能从代码反馈学习何时重新取证。评测同时比较同一基座有无 harness，因而能将接口本身和后训练的贡献分开。

## 核心原理

1. 持久 Python 内核保留图像来源、坐标系和证据变量；模型提交完整代码单元调用定位、分割、重建和几何工具，也可直接回答。
2. 用 24,405 条已验证教师轨迹做 SFT（含 3,117 条错误恢复），再在 16,000 道固定观测问题上做同题 8 条轨迹的 GRPO。工具反馈作为上下文而非 SFT 目标。
3. 评测时冻结参数，适配器提供原生动作和新的观测，继续沿用同一取证接口。另有独立的 VIGIL 动态环境延续训练实验。

### 流程总览

```mermaid
flowchart TD
  A["静态输入与可核验问题"] --> B["教师示范 SFT"]
  B --> C["GRPO：写代码、取证、修订"]
  C --> D["冻结 QA 后训练模型"]
  D --> E["闭环环境：旧证据与最新观测"]
  E --> F["工具计算与高层动作"]
  F --> G["环境返回新观测"]
  G --> E
```

## 实验与对比

| 证据 | 作者报告 | 使用条件 |
| --- | --- | --- |
| 表 2：12 个离线基准宏平均 | 62.40 → 73.44（基座与 EviPilot 同一 harness） | 单个子集不保证都提升 |
| 表 5：VIGIL | 同一 harness 的基座 39.5，QA 后训练 50.5；另追加动态训练 55.4 | Score 不等于真机成功率，区分冷启动与追加训练 |
| EmbodiedBench | 同一 harness 基座 EB-ALF/EB-HAB 61.3% / 53.3%，EviPilot 70.7% / 63.7% | 高层环境动作，不是底层执行时序或真实机器人测试 |

## 结论

适合把空间证据处理与机器人低层技能分离：用固定视觉问题训练高层推理，再测新观测到来后是否能持续修订。

## 源码运行时序图

**不适用。** 当前未核实可运行官方实现；上图是根据论文整理的方法流程，不是源码调用时序。

## 工程实践

复测保持工具版本、动作空间和预算不变，分别统计证据获取失败、已经看见但推理出错及动作失败；三维工具返回的重建单位不能默认是实际米制。

## 局限与风险

论文的闭环证据来自基准环境；工具规格与录制的成功轨迹不等于完整运行实现。不要把 VIGIL 的额外动态训练混入仅 QA 的迁移结果。

## 关联页面

- [机器人智能体 Harness](../methods/robot-agent-harness.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)

## 参考来源

- [论文 v1 核读归档](../../sources/papers/evipilot_arxiv_2612_05163.md)
- [官方项目与发布状态归档](../../sources/sites/evipilot.md)

## 推荐继续阅读

- [阅读原文及评测附录](https://arxiv.org/html/2612.05163v1)
- [查看官方项目](https://xpeng-robotics.github.io/EviPilot/)
