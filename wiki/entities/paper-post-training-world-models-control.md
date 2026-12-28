---
type: entity
project_id: post-training-world-models-control
arxiv: "2612.29520"
tags: [paper, world-model, jepa, planning, reinforcement-learning, oxford, mila, umontreal]
status: complete
updated: 2026-12-28
summary: "固定无参数 CEM 规划器，用 Hyperscale ES 零阶对偶低秩扰动直接按终端控制误差后训练世界模型权重，将四环境平均成功率从 67% 升至 88%、1/30 预算从 28% 升至 55%。"
original: ../../sources/papers/post-training-world-models-control-arxiv-2612-29520.md
sources:
  - ../../sources/papers/post-training-world-models-control-arxiv-2612-29520.md
  - ../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md
related:
  - ../methods/generative-world-models.md
  - ../methods/reinforcement-learning.md
  - ../concepts/world-action-models.md
  - ../overview/embodied-ai-year-end-39-projects-technology-map.md
---

# Post-training World Models for Control：面向控制的零阶世界模型后训练

[arXiv:2612.29520v1](https://arxiv.org/abs/2612.29520v1)

## 一句话定义

在标准 JEPA 离线预训练后，固定无参数 CEM 规划器并采用 Hyperscale ES 对偶低秩扰动，直接按不可微的下游规划终端距离误差零阶后训练世界模型本身，无需外部策略模块或手工辅助损失。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| JEPA | Joint-Embedding Predictive Architecture | 免像素重构的潜空间动力学预测架构 |
| ES | Evolutionary Strategies | 免梯度的零阶黑盒优化方法 |
| LeWM | LeWorldModel | 约 18M 参数端到端 LeJEPA 预训练基础世界模型 |
| CEM | Cross-Entropy Method | 无参数采样优化 MPC 规划器 |
| OWM | Online World-Modeling | 仅用在线数据继续优化 JEPA 损失的基线 |

## 核心信息

| 项目 | 说明 |
|------|------|
| 论文标题 | Post-training World Models for Control |
| 机构 | 牛津大学（University of Oxford）、蒙特利尔学习算法研究所（Mila）、蒙特利尔大学（Université de Montréal） |
| 版本 | arXiv:2612.29520v1（2026-12-17） |
| 评估环境 | TwoRoom、PushT、Reacher、OGBench-Cube（各 1,000 独立任务）+ `stable-envs` 80 环境 |
| 开源状态 | 截至 2026-12-28 原文未列公开仓库 |

## 为什么重要

JEPA 世界模型只为「单步/多步潜预测误差」而训，从未直接优化「下游规划成败」。以往改进依赖专家示范、手工辅助损失或强力学习型规划器——而接入外部策略模块时，策略可能只是学会「补偿模型缺陷」而非真正修好世界模型。

## 核心原理

1. **为什么不用外部策略**：实验证明 PPO 策略可在冻结的 LeWM 特征上同样学到高分，说明策略可绕过 WM 瑕疵；而固定无参数 CEM 与真实模拟器 Oracle 对比显示瓶颈确实在 WM 本身。
2. **Hyperscale ES 零阶后训练**：每步对权重 $W$ 采样 $P=1{,}024$ 组秩 $r=1$ 的对偶低秩扰动 $E_k = \frac{1}{\sqrt{r}}A_k B_k^\top$（无需显式物化完整扰动矩阵），分别让 $\theta_n \pm \nu E_k$ 经固定低预算 CEM（$64\times3, T=H=25$）在环境执行，以终端距离负值 $f(\theta_k) = -\|\mathbf{s}_{\mathrm{end}}-\mathbf{s}_g\|$ 作适应度并做镜像标准化更新。
3. **重塑 1,000 任务评测集**：指出原 `swm` 协议沿离线轨迹固定偏移采样存在 22% 起点–终点过近的简单题（随机策略可过），故改用与轨迹无关的 1,000 个独立任务（5 种子）评测。

## 流程总览

```mermaid
flowchart TD
  PRE["离线无专家数据 → LeJEPA 预训练 M_θ0"] --> PERT["采样 P=1024 组对偶秩-1 扰动 θ±νE_k"]
  PERT --> CEM["固定低预算 CEM（64×3, T=25）规划动作"]
  CEM --> ENV["环境执行 → 终端距离奖励 -||s_end - s_g||"]
  ENV --> UPD["适应度标准化 ES 更新 θ_{n+1}"]
  UPD --> PERT
  UPD --> EVAL["部署：标准/低预算（15 Hz）固定 CEM"]
```

## 源码运行时序图

**不适用**（截至 2026-12-28 原文未列公开代码仓库）。

## 实验与评测

- **四环境新基准（1,000 任务×5 种子）**：
  - **标准预算（$300\times10$，PushT $300\times30$，$T=50$）**：LeWM **67%** → 后训练 **88%**（TwoRoom 70.3→98.8、PushT 63.8→65.3、Reacher 77.3→94.1、Cube 56.6→93.3），均分与强图代价基线 NGC 持平且 Reacher/Cube 最高。
  - **低预算（$64\times3$，$T=25$，搜索量降至 ~1/31，可支撑 15 Hz vs 5 Hz）**：LeWM **28%** → 后训练 **55%**，在 TwoRoom 与 Cube 上低预算后训练版甚至超越未后训练 LeWM 的标准预算版。
- **对比在线基线（等交互预算）**：OWM、Filtered-OWM 与软化 CEM 的 REINFORCE 均难以稳定超越；持续刷更好的动力学数据不自动带来更好的规划。
- **规模与通用性**：`stable-envs` 80 环境不调超参即在 **52/80**（标准）和 **62/80**（低预算）显著提升；无需改架构即可迁至 **DINO-WM**（低预算四环境 +3.1 至 +16.4 pp；注意标准预算 PushT 降 13.5 pp）和像素扩散 **NanoWM**（Cube +24.8/+22.6 pp）。

## 与其他工作对比

- 相比 **Sub-JEPA / $\Sigma$-LeWM / SALT / Fast-LeWM**：不改动预训练损失、不引入逆动力学或手工投影，直接用任务结果作为训练信号（论文称「控制版 Bitter Lesson」）。
- 相比 [PAVXploreRL](paper-pavxplorerl.md)：后者用 DiffusionNFT + 奖励模型优化像素级视频世界模型的 PAV 质量；本工作针对潜在/生成规划世界模型直接优化闭环控制结果。

## 工程实践

- **训练期用低预算规划器反而更稳**：消融表明用高搜索预算后训练会让模型产生「对大搜索量的依赖」，低预算（$64\times3$）更能逼模型自身把表征和动力学修准。
- **不要从头纯靠控制目标端到端训 JEPA**：TwoRoom 实验表明缺乏防坍塌先验（如 SIGReg）时联合从头训练极易表征坍塌。

## 局限与风险

- 当前仍需在线环境交互和连续终端距离奖励，尚未支持纯离线或纯二值成败反馈。
- DINO-WM 在标准预算 PushT 上出现 -13.5 pp 退化，说明低预算后训练在个别强搜索场景仍可能存在偏移。
- 尚无公开代码与权重。

## 结论

**一句话总判：世界模型「动力学预测准」不等于「规划用得好」；固定简单规划器并用零阶 ES 按真实执行结果微调 WM，能同时提上限并把搜索预算压低 30 倍。**

1. **先预训练防坍塌，再控制后训练**：纯控制目标从头训会坍塌，二阶段范式类似 LLM 预训练+RLVR。
2. **用更弱规划器训练反而强化 WM 本身**：避免模型学会「抱大搜索预算大腿」。
3. **验证基准必须去偏**：固定偏移采样的简单对会严重掩盖真实控制差距。
4. **跨架构通用**：不仅限 LeJEPA，同样适用于冻结编码器的 DINO-WM 与扩散 NanoWM。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)
- [强化学习](../methods/reinforcement-learning.md)
- [世界–动作模型](../concepts/world-action-models.md)
- [具身智能年末 39 项目技术地图](../overview/embodied-ai-year-end-39-projects-technology-map.md)

## 参考来源

- [Post-training World Models for Control 论文全文归档（arXiv:2612.29520）](../../sources/papers/post-training-world-models-control-arxiv-2612-29520.md)
- [具身智能研究室年末 39 项目盘点](../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 推荐继续阅读

- [arXiv 原文 PDF](https://arxiv.org/pdf/2612.29520)
