---
type: entity
tags: [paper, humanoid, world-model, diffusion, locomotion, hmi-papers, humanoid-paper-notebooks]
status: complete
updated: 2026-12-12
arxiv: "2505.18780"
venue: "arXiv · 2026 v3"
original: ../../sources/papers/fan-dreampolicy-arxiv-2505-18780v3.md
related:
  - ../concepts/world-action-models.md
  - ../methods/dreamwaq.md
  - ../tasks/humanoid-locomotion.md
  - ./paper-notebook-advancing-humanoid-locomotion-mastering-challeng.md
  - ../queries/hmi-papers-coverage.md
  - ../overview/paper-notebook-category-05-locomotion.md
sources:
  - ../../sources/papers/fan-dreampolicy-arxiv-2505-18780v3.md
  - ../../sources/papers/hmi_p018_dreampolicy-humanoid-locomotion.md
  - ../../sources/papers/humanoid_pnb_one-policy-but-many-worlds-a-scalable-unified-po.md
  - ../../sources/repos/humanoid-motion-intelligence.md
summary: "DreamPolicy / One Policy but Many Worlds（arXiv:2505.18780，HMI P018）：自回归扩散世界模型生成未来状态，goal-conditioned RL 学统一多地形人形行走策略。"
---

# DreamPolicy：可扩展人形行走的统一世界模型策略 / A Unified World-model Policy for Scalable Humanoid Locomotion

**One Policy but Many Worlds / DreamPolicy**（[arXiv:2505.18780](https://arxiv.org/abs/2505.18780)，[项目页](https://dreampolicy.github.io/)）收录于 HMI **P018**。本页为该 arXiv 的**唯一详情节点**（同时承接 Paper Notebooks 占位名）。

## 一句话定义

先采多地形专家数据训自回归扩散世界模型生成未来状态，再以目标条件 RL 学统一跟踪策略，减少混合地形重复奖励工程。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 自回归扩散生成未来身体状态 |
| AMP | Adversarial Motion Prior | 在线判别器约束长时风格 |
| RL | Reinforcement Learning | goal-conditioned 统一策略 |
| PD | Proportional–Derivative | 关节目标跟踪 |

## 为什么重要

- 针对「每种地形一个专家」的扩展瓶颈，把统一阶段从重复奖励工程里解放出来。
- 生成的是未来状态而非最终力矩，保留低层纠偏空间。
- HMI 解读与 Paper Notebooks 占位合并，避免双节点。

## 核心原理

v3 §3–4：在多个地形上先训练专门的专家，收集轨迹以训练条件扩散去噪器。去噪器在当前局部高程和运动历史的条件下预测未来身体状态。单一策略用预测作为目标；训练奖励同时包括首帧追踪、基于预测转换训练的 AMP 风格项与常规机体正则。

```mermaid
flowchart LR
  A["多地形专家数据"] --> B["自回归扩散 WM"]
  B --> C["未来状态轨迹"]
  C --> D["goal-conditioned RL"]
  D --> E["统一关节目标策略"]
```

## 方法栈与流程

把核心原理落成两阶段可核对的流水线：

1. **多地形专家数据采集**：对每类地形先用专家（含奖励工程）采集示范数据——这一步仍需专家与奖励。
2. **自回归扩散世界模型训练**：用专家数据训练自回归扩散 WM，学会生成未来身体状态轨迹；AMP 判别器属于后续策略训练，并非扩散模型重建损失。
3. **未来状态生成**：WM 生成未来状态作为参考，输出的是状态而非最终力矩，保留低层纠偏空间。
4. **goal-conditioned RL 统一策略**：以生成的未来状态为目标条件，学一个统一跟踪策略覆盖多地形，减少混合地形的重复奖励工程。
5. **异步部署**：控制 50 Hz、感知约 20 Hz，论文另报约 20 ms 推理延迟；从异步缓冲取最新观测。

一句话读法：要点是「生成状态参考 + 统一跟踪」，不是消灭前期专家。

## 工程实践

| 检查项 | 建议 |
|--------|------|
| 开源 | 论文与项目页未见可核验的官方训练入口 |
| 频率 | 实机 50 Hz 控制和约 20 Hz 感知，不能把 20 ms 推理耗时换算成部署控制频率 |
| 对照 | 与去噪世界模型 loco（P017）分开比较问题接口 |

## 源码运行时序图

**不适用**（项目页未见稳定训练入口时不画伪时序图）。

## 实验与评测读法

- 表 1 是未见地形的**仿真**：坡桥成功率 92.77% 对蒸馏 65.48%，相差 27.29 个百分点；波浪和坡度两法均为 100%。成功率数完整通过；完成率量跌倒前走过的距离比例，不是同一指标。
- 表 2 的楼梯加崎岖地形，成功率为 88.46% 对 50.48%，相差 37.98 个百分点。图 5 的规模消融比较 5M 至 75M 条转换，不是 75M 个场景。
- §5.2 的 G1 实验是楼梯、坡道、间隙等**定性真机展示**。机载感知用 FAST-LIO2，计算量较大的模型推理放在外部电脑；不能外推为全部机载部署或真机成功率。

## 结论

**DreamPolicy 的要点是「生成状态参考 + 统一跟踪」，不是消灭前期专家。**

- 专家与奖励仍在数据采集阶段存在。
- 部署用异步缓冲隔开感知、推理与控制；论文未给出通用的端到端时延保证。
- 本页是 arXiv:2505.18780 唯一节点。

## 局限与风险

- 附录 E：高程编码仅为 MLP，统一策略不直接观测地形，而是依赖预测轨迹。陡变地形与未预见扰动下仍可能无法及时修正落脚。
- 开源边界可能变化，部署前再核项目页。

## 与其他工作对比

| 维度 | 本工作（DreamPolicy / P018） | [去噪 WM Loco / P017](./paper-notebook-advancing-humanoid-locomotion-mastering-challeng.md) | [DreamWaQ](../methods/dreamwaq.md) | [World Action Models](../concepts/world-action-models.md) |
|------|-----------------------------|--------------------------------------------------------------------------------------------|------------------------------------|-----------------------------------------------------------|
| 方法族 | 自回归扩散世界模型 + goal-conditioned RL | 去噪世界模型 + RL 策略 | 隐式地形想象（本体编码器）单阶段 RL | 世界-动作模型族（模型视角综述） |
| 世界模型角色 | **生成**未来身体状态轨迹作参考 | 从带噪观测**去噪**出潜在动态/表征 | CENet 从本体历史**推断**隐式地形上下文 | 联合建模世界演化与动作 |
| 关键假设 | 多地形专家数据可训出可生成的 WM | 观测噪声/地形不确定性可显式建模并剥离 | 盲走：仅本体历史即可支撑鲁棒行走 | 世界预测与动作可耦合学习 |
| 优化目标 | 统一多地形策略、减少重复奖励工程 | 对噪声观测/地形不确定性的鲁棒表征 | 无外感知的鲁棒行走 | 给族谱与评测坐标 |
| 关系/取舍 | 生成误差会累积；异步生成须可丢弃 | 强调鲁棒表征而非生成 | 最轻量的盲走基线 | 提供分类坐标，非单一系统 |

## 关联页面

- [人形运动控制](../tasks/humanoid-locomotion.md) — 从多地形人形行走任务比较未来状态预测的作用。
- [Denoising World Model Locomotion](./paper-notebook-advancing-humanoid-locomotion-mastering-challeng.md)
- [World Action Models](../concepts/world-action-models.md)
- [HMI 论文导读](../queries/hmi-papers-coverage.md)

## 参考来源

- [v3 原文核对与版本说明](../../sources/papers/fan-dreampolicy-arxiv-2505-18780v3.md)

- [hmi_p018_dreampolicy-humanoid-locomotion.md](../../sources/papers/hmi_p018_dreampolicy-humanoid-locomotion.md)
- [humanoid_pnb_one-policy-but-many-worlds-a-scalable-unified-po.md](../../sources/papers/humanoid_pnb_one-policy-but-many-worlds-a-scalable-unified-po.md)
- [humanoid-motion-intelligence.md](../../sources/repos/humanoid-motion-intelligence.md)

## 推荐继续阅读

- [arXiv:2505.18780](https://arxiv.org/abs/2505.18780)
- [项目页](https://dreampolicy.github.io/)
- [HMI P018](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P018.md)
