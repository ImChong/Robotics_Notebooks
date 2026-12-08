---
type: entity
tags: [curated-list, locomotion, humanoid, whole-body-control, reinforcement-learning, sustech]
status: complete
updated: 2026-12-07
related:
  - ../tasks/loco-manipulation.md
  - ../tasks/locomotion.md
  - ../concepts/whole-body-control.md
  - ./awesome-legged-locomotion-learning.md
  - ../../sources/repos/awesome-humanoid-robot-learning.md
  - ../methods/reinforcement-learning.md
sources:
  - ../../sources/repos/awesome-legged-robot-learning-clearlab.md
summary: "SUSTech ClearLab 维护的腿足机器人学习 arXiv 精选：Locomotion、Loco-Manipulation/WBC、Physics-Based Character Animation 三线索引。"
original:
  - ../../sources/repos/awesome-legged-robot-learning-clearlab.md
---

# Awesome-Legged-Robot-Learning（ClearLab @ SUSTech）

[`clearlab-sustech/Awesome-Legged-Robot-Learning`](https://github.com/clearlab-sustech/Awesome-Legged-Robot-Learning) 是南方科技大学 **ClearLab** 维护的 **腿足机器人学习** 论文精选，覆盖 RL、Sim2Real 与人形 **全身控制 / loco-manipulation** 前沿 arXiv 条目。

## 一句话定义

**2024–2025 腿足学习 arXiv 快讯索引** — 三线分区（Locomotion / WBC / Character Animation）追踪 parkour、HOMIE/TWIST 与 MaskedMimic 等热点。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBC | Whole-Body Control | Loco-Manipulation 分区核心 |
| RL | Reinforcement Learning | Locomotion 主线 |
| AMP | Adversarial Motion Priors | Character Animation 区代表 |
| Sim2Real | Simulation to Real | 与 locomotion 论文交叉 |
| H2H | Human-to-Humanoid | 遥操作/影子学习条目 |

## 为什么重要

- **人形 WBC 密度高：** Loco-Manipulation 区集中 HOMIE、TWIST、HOVER、BeyondMimic、SONIC 等 2024–2025 代表工作，适合跟踪 **全身技能** 而非仅四足 trotting。
- **与 YanjieZe 人形清单互补：** Acknowledgements 明确引用 [awesome-humanoid-robot-learning](https://github.com/YanjieZe/awesome-humanoid-robot-learning)；ClearLab 版更短、更新 arXiv 尾部。
- **Character Animation 桥：** DeepMimic / AMP / MaskedMimic 区帮助把 **图形学 motion prior** 与腿足 RL 文献对齐。

## 核心原理

| 分区 | 代表方向 |
|------|----------|
| Locomotion | DreamWaQ、Parkour、Multi-Loco、LocoFormer |
| Loco-Manipulation & WBC | GR00T N1、ASAP、LangWBC、KungfuBot |
| Physics-Based Character Animation | AMP、MaskedMimic、TokenHSI、BFM |

## 机制与架构图

```mermaid
flowchart TD
  Root["Awesome-Legged-Robot-Learning（ClearLab 2024-2025 arXiv 精选）"] --> T1["Locomotion（DreamWaQ、Parkour、Multi-Loco、LocoFormer）"]
  Root --> T2["Loco-Manipulation & WBC（HOMIE、TWIST、HOVER、GR00T N1、ASAP、LangWBC、KungfuBot）"]
  Root --> T3["Physics-Based Character Animation（DeepMimic、AMP、MaskedMimic、TokenHSI、BFM）"]
  T3 -->|"图形学 motion prior 桥接"| T2
  Ref["awesome-humanoid-robot-learning（Acknowledgements 引用对照）"] --> Root
```

## 源码运行时序图

**不适用**。ClearLab 维护腿式机器人论文导航，README 中链接的各方法另有训练实现。

> 核对依据（2026-12-07）：[`clearlab-sustech/Awesome-Legged-Robot-Learning@79de729c`](https://github.com/clearlab-sustech/Awesome-Legged-Robot-Learning/tree/79de729c6751dbbfa45ba46b21381ce8dbed436a) 的 [`README.md`](https://github.com/clearlab-sustech/Awesome-Legged-Robot-Learning/blob/79de729c6751dbbfa45ba46b21381ce8dbed436a/README.md)。

## 局限与使用注意

- **体量较小（~27 stars）：** 依赖 ClearLab 手动维护；遗漏项可对照 [gaiyi7788 腿足清单](./awesome-legged-locomotion-learning.md) 与 [awesome-humanoid-robot-learning](../../sources/repos/awesome-humanoid-robot-learning.md)。
- **仅 arXiv 链接：** 无代码/开源 badge；复现前须打开各论文项目页（见 ingest 步骤 2.5）。
- **MIT 列表、条目各自许可：** 列表文本 MIT；论文与代码遵循原作者。

## 工程实践

从机器人类型和任务分类定位论文，再核对原论文对硬件、训练环境和数据集的定义。

## 关联页面

- [Loco-Manipulation](../tasks/loco-manipulation.md)
- [Whole-Body Control](../concepts/whole-body-control.md)
- [awesome-legged-locomotion-learning](./awesome-legged-locomotion-learning.md)
- [Locomotion](../tasks/locomotion.md)

## 参考来源

- [sources/repos/awesome-legged-robot-learning-clearlab.md](../../sources/repos/awesome-legged-robot-learning-clearlab.md)

## 推荐继续阅读

- GitHub：<https://github.com/clearlab-sustech/Awesome-Legged-Robot-Learning>
- [awesome-humanoid-robot-learning](https://github.com/YanjieZe/awesome-humanoid-robot-learning)
