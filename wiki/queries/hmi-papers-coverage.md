---
title: HMI 论文总索引 · 阅读导航
type: query
status: complete
created: 2026-07-31
updated: 2026-12-11
summary: 具身智能研究室论文总索引（P001–P191）的站内阅读导航：每条论文对应站内哪一页、按主题怎么串着读。
sources:
  - ../../sources/repos/humanoid-motion-intelligence.md
original:
  - ../../sources/repos/hmi_papers_index_reading_0995944.md
---

> **Query 产物**：「论文总索引里的这篇，站内有没有对应的详情页、同主题还有哪些？」
> 综合来源：[Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)、上游 [论文与项目 README](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/README.md)、姊妹导读 [HMI 开源项目主表 · 阅读导航](./hmi-opensource-projects-coverage.md)

# HMI 论文总索引 · 阅读导航

## 一句话定义

这是一张**论文导读表**：把 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 的 [论文与项目](https://github.com/RealXiaoze/humanoid-motion-intelligence/tree/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE) 总索引逐条接到站内详情页，方便你按稳定编号（Pxxx）定位与串读。上游现为 **191** 条（`P001`–`P191`）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| HMI | Humanoid Motion Intelligence | 具身智能研究室人形运动智能知识库 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| WBC | Whole-Body Control | 全身控制 |
| LocoManip | Loco-Manipulation | 移动操作 |
| Sim2Real | Simulation to Real | 仿真到真机 |
| AMP | Adversarial Motion Prior | 对抗运动先验 |

## 为什么重要

- **目录 → 正文。** 上游擅长按问题地图策展；本库负责可交叉引用的机制/工程深读。
- **同一论文只有一页。** 已有详情页的论文，导读直接指向那一页。
- **与开源主表互补。** 代码入口见 [开源项目主表导读](./hmi-opensource-projects-coverage.md)；本页覆盖论文解读 ID（P001–P191）。

## 核心原理

输入是上游 `Pxxx` 稳定编号与分组；机制是「同主题共用一页、缺口显式标待补」；输出是可点开的本库详情或明确的待补清单。不把上游条目数当成方法贡献。

## 怎么用

1. 在上游总索引或本页分组找到 `Pxxx`。
2. 左侧链到 HMI 逐篇解读；右侧进入本库详情。
3. 若多个 Pxxx 指向同一页（如 RT-1/RT-2），先读该页开头说明再分支。

| 规模 | 说明 |
|------|------|
| 上游论文条目（2026-09-10） | **191**（`P001`–`P191`） |
| 已接到本库详情 | **184**（P001–P145 全覆盖 + P146–P191 中 39 条复用已有页） |
| 待补独立详情 | **7**：P155 StableMimic、P167 VITRA、P169 Phantom、P171 DexMV、P175 DexNDM、P184 VINE、P185 ALOE — 站内暂无详情页，先读上游 `Pxxx` |
| 2026-07-31 快照 | 当时 145/145；本次只增量挂接，不重做旧表 |

## 工程实践

| 场景 | 做法 |
|------|------|
| 对照上游一篇论文 | 先点本页左侧 `Pxxx` 读策展摘要，再点右侧本库详情看机制/评测/开源边界 |
| 发现待补行 | 站内暂无详情页，先读上游解读；补上后会在本页更新 |
| 查代码 | 论文开源标注以 arXiv / 项目页为准，仓库入口见 [开源主表导读](./hmi-opensource-projects-coverage.md) |

## 导读总表（按上游分组）

### 动作数据与重定向（17）

| HMI | 论文 | 本库详情 |
| --- | --- | --- |
| [P078](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P078.md) | NMR | [NMR](../methods/neural-motion-retargeting-nmr.md) |
| [P118](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P118.md) | GRAIL | [GRAIL](../entities/paper-grail.md) |
| [P122](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P122.md) | DDR | [DDR](../entities/ddr-direct-dynamics-retargeting.md) |
| [P123](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P123.md) | DynaRetarget | [DynaRetarget](../entities/paper-notebook-dynaretarget-dynamically-feasible-retargeting-us.md) |
| [P124](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P124.md) | BifrostUMI | [BifrostUMI](../entities/paper-bifrost-umi.md) |
| [P077](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P077.md) | GMR | [GMR](../methods/motion-retargeting-gmr.md) |
| [P079](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P079.md) | OmniRetarget | [OmniRetarget](../entities/paper-hrl-stack-03-omniretarget.md) |
| [P121](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P121.md) | WHAM | [WHAM](../entities/wham-world-human-motion.md) |
| [P026](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P026.md) | PHC | [PHC](../entities/phc.md) |
| [P045](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P045.md) | HumanoidMimicGen | [HumanoidMimicGen](../entities/paper-humanoidmimicgen.md) |
| [P075](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P075.md) | GVHMR | [GVHMR](../entities/gvhmr.md) |
| [P076](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P076.md) | TRAM | [TRAM](../entities/paper-tram-global-human-motion.md) |
| [P158](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P158.md) | Shooting for Contact | [Shooting for Contact](../entities/paper-shooting-for-contact.md) |
| [P183](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P183.md) | Open-AoE | [Open-AoE](../entities/cn-os-open-aoe.md) |
| [P188](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P188.md) | EgoExoMoCap | [EgoExoMoCap](../entities/paper-egoexomocap.md) |
| [P190](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P190.md) | World In Your Hands | [World In Your Hands](../entities/paper-wiyh.md) |
| [P171](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P171.md) | DexMV | 本库待补独立详情（先读上游 P171） |

### Locomotion与运动先验（39）

| HMI | 论文 | 本库详情 |
| --- | --- | --- |
| [P106](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P106.md) | State-Dependent AMP | [State-Dependent AMP](../entities/paper-unified-walk-run-recovery-sdamp.md) |
| [P128](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P128.md) | X-Loco | [X-Loco](../entities/x-loco-humanoid.md) |
| [P132](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P132.md) | Hiking in the Wild | [Hiking in the Wild](../entities/paper-hiking-in-the-wild.md) |
| [P133](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P133.md) | PHP | [PHP](../entities/paper-hrl-stack-22-perceptive-humanoid-parkour.md) |
| [P137](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P137.md) | SMP | [SMP](../methods/smp.md) |
| [P080](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P080.md) | BFM-Zero | [BFM-Zero](../entities/paper-bfm-zero.md) |
| [P108](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P108.md) | SafeFall | [SafeFall](../entities/paper-hrl-stack-41-safefall.md) |
| [P126](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P126.md) | MoRE | [MoRE](../entities/paper-amp-survey-08-more.md) |
| [P129](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P129.md) | DBHL | [DBHL](../entities/paper-notebook-humanoid-whole-body-locomotion-on-narrow-terrain.md) |
| [P136](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P136.md) | GMP | [GMP](../entities/paper-motion-cerebellum-t-gmp.md) |
| [P014](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P014.md) | Real-World Humanoid Locomotion | [Real-World Humanoid Locomotion](../entities/paper-digit-humanoid-locomotion-rl.md) |
| [P015](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P015.md) | Humanoid-Gym | [Humanoid-Gym](../entities/humanoid-gym.md) |
| [P125](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P125.md) | DreamWaQ | [DreamWaQ](../methods/dreamwaq.md) |
| [P130](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P130.md) | Robot Parkour | [Robot Parkour](../entities/paper-robot-parkour-learning.md) |
| [P012](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P012.md) | Robust Perceptive Locomotion | [Robust Perceptive Locomotion](../entities/paper-robust-perceptive-locomotion-wild.md) |
| [P023](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P023.md) | AMP Locomotion | [AMP Locomotion](../entities/paper-amp-locomotion-quadruped-rewards.md) |
| [P024](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P024.md) | ASE | [ASE](../methods/ase.md) |
| [P009](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P009.md) | RMA | [RMA](../entities/paper-rma-rapid-motor-adaptation.md) |
| [P010](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P010.md) | Learning to Walk in Minutes | [Learning to Walk in Minutes](../entities/legged-gym.md) |
| [P022](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P022.md) | AMP | [AMP](../entities/paper-amp-survey-01-amp.md) |
| [P008](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P008.md) | Challenging Terrain Locomotion | [Challenging Terrain Locomotion](../entities/paper-notebook-learning-quadrupedal-locomotion-over-challenging.md) |
| [P007](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P007.md) | Agile Motor Skills | [Agile Motor Skills](../methods/actuator-network.md) |
| [P144](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P144.md) | Sim-to-Real 2018 | [Sim-to-Real 2018](../entities/paper-tan-quadruped-agile-locomotion-sim2real.md) |
| [P038](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P038.md) | Perceptive BFM | [Perceptive BFM](../entities/paper-perceptive-bfm.md) |
| [P036](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P036.md) | BFM | [BFM](../entities/paper-behavior-foundation-model-humanoid.md) |
| [P016](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P016.md) | Humanoid Parkour | [Humanoid Parkour](../entities/paper-notebook-humanoid-parkour-learning.md) |
| [P013](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P013.md) | Extreme Parkour | [Extreme Parkour](../entities/extreme-parkour.md) |
| [P025](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P025.md) | CALM | [CALM](../entities/paper-bfm-19-calm.md) |
| [P027](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P027.md) | PULSE | [PULSE](../entities/pulse-physics.md) |
| [P011](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P011.md) | Rapid Locomotion | [Rapid Locomotion](../entities/paper-rapid-locomotion-rl.md) |
| [P019](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P019.md) | LEGO-H | [LEGO-H](../entities/paper-notebook-let-humanoids-hike-integrative-skill-development.md) |
| [P070](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P070.md) | BFM Survey | [BFM Survey](../entities/paper-bfm-survey-tpami-2025.md) |
| [P147](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P147.md) | GaitSpan | [GaitSpan](../entities/paper-gaitspan-humanoid-locomotion-walking-running.md) |
| [P148](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P148.md) | ADP | [ADP](../entities/paper-adp.md) |
| [P149](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P149.md) | DPL | [DPL](../entities/paper-notebook-dpl-depth-only-perceptive-humanoid-locomotion-vi.md) |
| [P150](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P150.md) | Light-Loco-Parkour | [Light-Loco-Parkour](../entities/paper-light-loco-parkour.md) |
| [P159](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P159.md) | GPC | [GPC](../entities/paper-gpc-generative-pretrained-controllers.md) |
| [P160](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P160.md) | P³ | [P³](../entities/paper-p3.md) |
| [P182](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P182.md) | Vision-Driven Soccer | [Vision-Driven Reactive Soccer](../entities/paper-hrl-stack-26-learning-vision-driven-reactive-socc.md) |

### 动作跟踪与全身控制（40）

| HMI | 论文 | 本库详情 |
| --- | --- | --- |
| [P037](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P037.md) | XHugWBC | [XHugWBC](../entities/paper-xhugwbc-cross-humanoid.md) |
| [P102](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P102.md) | OmniTrack | [OmniTrack](../entities/paper-hrl-stack-12-omnitrack.md) |
| [P104](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P104.md) | HoloMotion-1 | [HoloMotion-1](../entities/holomotion.md) |
| [P105](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P105.md) | LIMMT | [LIMMT](../entities/paper-humanoid-gpt.md) |
| [P107](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P107.md) | OmniXtreme | [OmniXtreme](../entities/paper-hrl-stack-16-omnixtreme.md) |
| [P134](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P134.md) | Heracles | [Heracles](../entities/paper-heracles-humanoid-diffusion.md) |
| [P034](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P034.md) | BeyondMimic | [BeyondMimic](../methods/beyondmimic.md) |
| [P035](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P035.md) | SONIC | [SONIC](../entities/nvidia-sonic.md) |
| [P088](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P088.md) | TWIST | [TWIST](../entities/paper-twist.md) |
| [P089](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P089.md) | TWIST2 | [TWIST2](../entities/paper-twist2.md) |
| [P090](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P090.md) | GMT | [GMT](../entities/paper-gmt.md) |
| [P091](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P091.md) | UniTracker | [UniTracker](../entities/paper-loco-manip-161-024-unitracker.md) |
| [P100](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P100.md) | GenMimic | [GenMimic](../entities/paper-hrl-stack-04-from-generated-human-videos-to-physi.md) |
| [P103](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P103.md) | Any2Track | [Any2Track](../methods/any2track.md) |
| [P127](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P127.md) | ALMI | [ALMI](../entities/paper-amp-survey-07-adversarial-locomotion-and-motion-im.md) |
| [P131](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P131.md) | Embrace Collisions | [Embrace Collisions](../entities/paper-amp-survey-19-embrace-collisions.md) |
| [P135](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P135.md) | ADD | [ADD](../methods/add.md) |
| [P028](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P028.md) | ExBody | [ExBody](../entities/paper-exbody-expressive-humanoid.md) |
| [P029](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P029.md) | H2O | [H2O](../entities/human2humanoid.md) |
| [P030](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P030.md) | OmniH2O | [OmniH2O](../entities/paper-hrl-stack-08-omnih2o.md) |
| [P032](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P032.md) | HumanPlus | [HumanPlus](../entities/paper-loco-manip-161-012-humanplus.md) |
| [P101](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P101.md) | MaskedMimic | [MaskedMimic](../entities/paper-bfm-17-maskedmimic.md) |
| [P021](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P021.md) | DeepMimic | [DeepMimic](../methods/deepmimic.md) |
| [P020](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P020.md) | Deep Whole-Body Parkour | [Deep Whole-Body Parkour](../entities/paper-deep-whole-body-parkour.md) |
| [P039](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P039.md) | AnyBody | [AnyBody](../entities/paper-anybody-keypoint-humanoid-control.md) |
| [P041](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P041.md) | MOSAIC | [MOSAIC](../entities/paper-loco-manip-161-014-mosaic.md) |
| [P031](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P031.md) | HOVER | [HOVER](../entities/paper-bfm-14-hover.md) |
| [P040](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P040.md) | Humanoid-GPT | [Humanoid-GPT](../entities/paper-humanoid-gpt.md) |
| [P151](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P151.md) | ScaleBFM | [ScaleBFM](../entities/paper-scaling-bfm-humanoid.md) |
| [P152](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P152.md) | YAHMP | [YAHMP](../entities/paper-yahmp.md) |
| [P153](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P153.md) | Extreme-RGMT | [Extreme-RGMT](../entities/paper-extreme-rgmt.md) |
| [P154](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P154.md) | RobotDancing | [RobotDancing](../entities/paper-notebook-robotdancing-residual-action-rl-enables-robust-l.md) |
| [P155](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P155.md) | StableMimic | 本库待补独立详情（先读上游 P155） |
| [P156](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P156.md) | PFM-HR | [PFM-HR](../entities/paper-pfm-hr.md) |
| [P157](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P157.md) | Teleopit | [Teleopit](../entities/paper-teleopit.md) |
| [P163](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P163.md) | HumanTracker | [HumanTracker](../entities/paper-humantracker.md) |
| [P176](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P176.md) | ZEST | [ZEST](../entities/paper-zest.md) |
| [P179](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P179.md) | SONIC-Transfer | [SONIC-Transfer](../entities/paper-sonic-transfer.md) |
| [P189](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P189.md) | RGMT | [Any2Track & RGMT](../methods/any2track.md) · 同主题共用 |
| [P191](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P191.md) | AdaPT | [AdaPT](../entities/paper-adapt.md) |

### LocoManip（31）

| HMI | 论文 | 本库详情 |
| --- | --- | --- |
| [P094](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P094.md) | SceneBot | [SceneBot](../entities/paper-scenebot.md) |
| [P095](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P095.md) | CEER | [CEER](../entities/paper-motion-cerebellum-ceer.md) |
| [P098](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P098.md) | HumanX | [HumanX](../entities/paper-hrl-stack-05-humanx.md) |
| [P110](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P110.md) | SplitAdapter | [SplitAdapter](../entities/paper-splitadapter-load-aware-loco-manipulation.md) |
| [P111](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P111.md) | HANDOFF | [HANDOFF](../entities/paper-motion-cerebellum-handoff.md) |
| [P119](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P119.md) | OASIS | [OASIS](../entities/paper-loco-manip-04-oasis.md) |
| [P138](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P138.md) | OmniContact | [OmniContact](../entities/paper-omnicontact-humanoid-loco-manipulation.md) |
| [P139](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P139.md) | CoorDex | [CoorDex](../entities/paper-coordex-dexterous-humanoid-loco-manipulation.md) |
| [P140](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P140.md) | WT-UMI | [WT-UMI](../entities/paper-loco-manip-07-wt-umi.md) |
| [P141](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P141.md) | OpenHLM | [OpenHLM](../entities/paper-loco-manip-161-154-openhlm.md) |
| [P044](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P044.md) | FALCON | [FALCON](../entities/paper-loco-manip-161-109-falcon.md) |
| [P083](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P083.md) | GentleHumanoid | [GentleHumanoid](../entities/paper-gentlehumanoid.md) |
| [P084](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P084.md) | FACET | [FACET](../entities/facet-impedance.md) |
| [P085](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P085.md) | SoftMimic | [SoftMimic](../entities/paper-notebook-softmimic-learning-compliant-whole-body-control.md) |
| [P086](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P086.md) | CHIP | [CHIP](../entities/paper-hrl-stack-36-chip.md) |
| [P087](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P087.md) | Hold My Beer / SoFTA | [Hold My Beer / SoFTA](../entities/paper-notebook-learning-gentle-humanoid-locomotion-and-end-effe.md) |
| [P092](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P092.md) | DoorMan | [DoorMan](../entities/paper-doorman-opening-sim2real-door.md) |
| [P093](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P093.md) | VIRAL | [VIRAL](../entities/paper-viral-humanoid-visual-sim2real.md) |
| [P096](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P096.md) | ULC | [ULC](../entities/paper-loco-manip-161-048-ulc.md) |
| [P099](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P099.md) | HDMI | [HDMI](../entities/paper-hrl-stack-06-hdmi.md) |
| [P109](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P109.md) | SkillBlender | [SkillBlender](../entities/paper-loco-manip-161-077-skillblender.md) |
| [P112](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P112.md) | Thor | [Thor](../entities/paper-hrl-stack-42-thor.md) |
| [P042](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P042.md) | Deep Whole-Body Control | [Deep Whole-Body Control](../entities/paper-deep-whole-body-control-loco-manip.md) |
| [P047](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P047.md) | EgoHumanoid | [EgoHumanoid](../entities/paper-loco-manip-161-060-egohumanoid.md) |
| [P043](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P043.md) | VBC | [VBC](../entities/paper-visual-whole-body-control-vbc.md) |
| [P049](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P049.md) | HAIC | [HAIC](../entities/paper-haic.md) |
| [P046](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P046.md) | DemoHLM | [DemoHLM](../entities/paper-loco-manip-161-136-demohlm.md) |
| [P069](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P069.md) | Humanoid Loco-Manipulation Survey | [Humanoid Loco-Manipulation Survey](../entities/paper-humanoid-loco-manipulation-survey.md) |
| [P164](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P164.md) | DPC | [DPC](../entities/paper-dpc.md) |
| [P175](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P175.md) | DexNDM | 本库待补独立详情（先读上游 P175） |
| [P180](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P180.md) | HTD | [Humanoid Touch Dream](../entities/paper-humanoid-touch-dream.md) |

### 世界模型、VLA与Agent（47）

| HMI | 论文 | 本库详情 |
| --- | --- | --- |
| [P081](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P081.md) | MotionWAM | [MotionWAM](../entities/paper-motionwam-humanoid-loco-manipulation-wam.md) |
| [P082](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P082.md) | HoloAgent-0 | [HoloAgent-0](../entities/holoagent.md) |
| [P113](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P113.md) | DreamZero | [DreamZero](../entities/paper-notebook-dreamzero-world-action-models-are-zero-shot-poli.md) |
| [P114](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P114.md) | DreamDojo | [DreamDojo](../entities/paper-hrl-stack-35-dreamdojo.md) |
| [P116](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P116.md) | WorldArena | [WorldArena](../entities/worldarena.md) |
| [P060](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P060.md) | GR00T N1 | [GR00T N1](../entities/paper-hrl-stack-34-gr00t-n1.md) |
| [P097](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P097.md) | WholeBodyVLA | [WholeBodyVLA](../entities/paper-hrl-stack-30-wholebodyvla.md) |
| [P115](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P115.md) | GigaWorld-0 | [GigaWorld-0](../entities/gigaworld-0.md) |
| [P056](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P056.md) | Octo | [Octo](../entities/paper-octo.md) |
| [P057](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P057.md) | OpenVLA | [OpenVLA](../entities/paper-openvla.md) |
| [P058](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P058.md) | π0 | [π0](../methods/pi0-policy.md) |
| [P050](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P050.md) | Diffusion Policy | [Diffusion Policy](../methods/diffusion-policy.md) |
| [P051](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P051.md) | ACT / ALOHA | [ACT / ALOHA](../methods/action-chunking.md) |
| [P053](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P053.md) | PaLM-E | [PaLM-E](../entities/paper-palm-e-embodied-language-model.md) |
| [P054](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P054.md) | RT-2 | [RT-2](../methods/robotics-transformer-rt-series.md) |
| [P055](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P055.md) | Open X-Embodiment | [Open X-Embodiment](../entities/paper-open-x-embodiment.md) |
| [P065](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P065.md) | DreamerV3 | [DreamerV3](../entities/paper-shenlan-wm-13-dreamerv3.md) |
| [P052](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P052.md) | RT-1 | [RT-1](../methods/robotics-transformer-rt-series.md) |
| [P064](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P064.md) | Dreamer | [Dreamer](../entities/paper-dreamer-latent-imagination.md) |
| [P063](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P063.md) | PlaNet | [PlaNet](../entities/paper-planet-latent-dynamics.md) |
| [P018](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P018.md) | DreamPolicy | [DreamPolicy](../entities/paper-notebook-one-policy-but-many-worlds-a-scalable-unified-po.md) |
| [P059](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P059.md) | π0.5 | [π0.5](../entities/paper-pi05-open-world-vla.md) |
| [P061](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P061.md) | Gemini Robotics | [Gemini Robotics](../entities/gemini-robotics.md) |
| [P067](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P067.md) | V-JEPA 2 | [V-JEPA 2](../entities/paper-vjepa2.md) |
| [P068](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P068.md) | GR00T-Dreams | [GR00T-Dreams](../entities/paper-gr00t-dreams-synthetic-trajectories.md) |
| [P017](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P017.md) | Denoising World Model Locomotion | [Denoising World Model Locomotion](../entities/paper-notebook-advancing-humanoid-locomotion-mastering-challeng.md) |
| [P066](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P066.md) | UniSim | [UniSim](../entities/paper-unisim.md) |
| [P062](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P062.md) | LeVERB | [LeVERB](../entities/paper-bfm-36-leverb.md) |
| [P072](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P072.md) | Embodied World Model Survey | [Embodied World Model Survey](../entities/paper-embodied-world-model-survey.md) |
| [P071](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P071.md) | VLA Survey | [VLA Survey](../entities/paper-vla-survey-embodied.md) |
| [P162](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P162.md) | G0.5 | [G0.5](../entities/paper-galaxea-g05.md) |
| [P165](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P165.md) | Being-H0 | [Being-H0](../entities/paper-notebook-being-h0-vision-language-action-pretraining-from.md) |
| [P166](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P166.md) | Being-H0.5 | [Being-H 开源栈](../entities/cn-os-being-h.md) · 同家族共用 |
| [P167](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P167.md) | VITRA | 本库待补独立详情（先读上游 P167） |
| [P168](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P168.md) | EgoVLA | [EgoVLA](../entities/paper-loco-manip-161-161-egovla.md) |
| [P169](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P169.md) | Phantom | 本库待补独立详情（先读上游 P169） |
| [P170](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P170.md) | EgoMimic | [EgoMimic](../entities/paper-ego-03-egomimic.md) |
| [P172](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P172.md) | GEN-0 | [Generalist AI](../entities/generalist-ai-robotics.md) · 产品线入口 |
| [P173](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P173.md) | WAM-TTT | [WAM-TTT](../entities/paper-wam-ttt-human-video-test-time-steering.md) |
| [P174](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P174.md) | LDA-1B | [LDA-1B](../entities/paper-sa-2602-12215-lda-1b-scaling-latent-dynamics-action-model-via.md) |
| [P177](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P177.md) | Riemann-1.0 | [Riemann-1.0](../entities/paper-riemann-1.md) |
| [P178](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P178.md) | Matrix-Game 3.5 | [Matrix-Game 3.x 策展](../entities/paper-sa-2604-08995-matrix-game-3-0-real-time-and-streaming-interact.md) · 3.5 细节以上游为准 |
| [P181](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P181.md) | EATR-Stereo | [EATR-Stereo](../entities/paper-eatr-stereo.md) |
| [P184](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P184.md) | VINE | 本库待补独立详情（先读上游 P184） |
| [P185](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P185.md) | ALOE | 本库待补独立详情（先读上游 P185） |
| [P186](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P186.md) | Zero-WAM | [Zero-WAM](../entities/paper-zero-wam.md) |
| [P187](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P187.md) | WALL-SS | [WALL-SS](../entities/paper-wall-ss.md) |

### 工程与实机部署（17）

| HMI | 论文 | 本库详情 |
| --- | --- | --- |
| [P117](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P117.md) | EmbodiedGen V2 | [EmbodiedGen V2](../entities/paper-embodiedgen-v2-sim-ready-world-engine.md) |
| [P142](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P142.md) | SafeWBC | [SafeWBC](../entities/paper-motion-cerebellum-safewbc.md) |
| [P143](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P143.md) | PRIME | [PRIME](../entities/prime-system-id.md) |
| [P033](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P033.md) | ASAP | [ASAP](../entities/paper-notebook-asap-aligning-simulation-and-real-world-physics.md) |
| [P120](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P120.md) | Humanoid Everyday | [Humanoid Everyday](../entities/humanoid-everyday-dataset.md) |
| [P145](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P145.md) | ToddlerBot | [ToddlerBot](../entities/paper-loco-manip-161-141-toddlerbot.md) |
| [P073](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P073.md) | Berkeley Humanoid | [Berkeley Humanoid](../entities/paper-notebook-berkeley-humanoid-a-research-platform-for-learni.md) |
| [P006](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P006.md) | Crocoddyl | [Crocoddyl](../entities/crocoddyl.md) |
| [P074](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P074.md) | Contact-Aided InEKF | [Contact-Aided InEKF](../entities/paper-notebook-contact-aided-invariant-ekf-for-legged-robots.md) |
| [P004](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P004.md) | Momentum Control | [Momentum Control](../entities/paper-momentum-control-hierarchical-id.md) |
| [P005](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P005.md) | Atlas Locomotion | [Atlas Locomotion](../entities/paper-atlas-locomotion-optimization-stack.md) |
| [P003](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P003.md) | Stack of Tasks | [Stack of Tasks](../entities/paper-hmi-stack-of-tasks.md) |
| [P002](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P002.md) | Whole-Body Behaviors | [Whole-Body Behaviors](../entities/paper-whole-body-behaviors-primitives.md) |
| [P001](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P001.md) | Operational Space Formulation | [Operational Space Formulation](../entities/paper-operational-space-formulation.md) |
| [P048](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P048.md) | SIMPLE | [SIMPLE](../entities/paper-loco-manip-161-075-simple.md) |
| [P146](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P146.md) | PACE | [PACE](../entities/paper-pace-sim2real-legged-robots.md) |
| [P161](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P161.md) | HumanoidVLN | [HumanoidVLN](../entities/paper-humanoidvln.md) |

## 新增论文（P191 快照之后）

本页上游编号表仍是 2026-09-10 的 P001–P191 快照；以下是之后站内新增的相关论文，不计入该快照条目数：

- [Continual Humanoid Motion Learning](../entities/paper-continual-humanoid-motion-learning.md) — arXiv:2610.04231，持续人形动作学习、相似度引导 LoRA-PNN。

## 流程与架构图

```mermaid
flowchart TD
    In["确定研究主题或上游论文编号 P001-P191"] --> Grp["定位所属分组: 动作重定向 / Locomotion / 动作跟踪与WBC / LocoManip / 世界模型与VLA / 工程部署"]
    Grp --> Cov{"站内是否已覆盖详情 (184 vs 7)?"}
    Cov -->|已覆盖 184 条| Multi{"是否多 Pxxx 共用一页?"}
    Multi -->|共用一页| Read1["先读页面开头分支说明再精读"]
    Multi -->|独立详情页| Read2["直接阅读机制 / 评测 / 开源边界"]
    Cov -->|待补 7 条或 P191 之后新增| Up["先读上游 HMI 逐篇解读与新增论文列表"]
    Read1 & Read2 & Up --> Code["需要源码仓库入口时跳转 HMI 开源项目主表导读"]
```

## 局限与风险

- **导读是快照，不是镜像。** 上游会继续加 `Pxxx`；本页以 2026-09-10 的 191 条为准，新增条目先读上游总索引。
- **7 条暂无站内详情页**：StableMimic / VITRA / Phantom / DexMV / DexNDM / VINE / ALOE，先读上游解读。
- **同主题共用一页**（如 RGMT 挂 Any2Track、GEN-0 挂 Generalist AI、Matrix-Game 3.5 挂 3.x 策展）时，先看该页开头说明再分支。

## 关联页面

- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)
- [HMI 开源项目主表 · 阅读导航](./hmi-opensource-projects-coverage.md)
- [开源运动控制项目结构化摘要](./open-source-motion-control-projects.md)
- [运动控制主路线](../../roadmap/motion-control.md)

## 参考来源

- [sources/repos/humanoid-motion-intelligence.md](../../sources/repos/humanoid-motion-intelligence.md)
- [HMI 论文与项目 README](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/README.md)
- [HMI 开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)

## 推荐继续阅读

- [上游论文逐篇解读目录](https://github.com/RealXiaoze/humanoid-motion-intelligence/tree/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB)
- [人形 RL 身体系统栈](../overview/humanoid-rl-motion-control-body-system-stack.md)
- [人形 Loco-Manip 161 篇技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)
