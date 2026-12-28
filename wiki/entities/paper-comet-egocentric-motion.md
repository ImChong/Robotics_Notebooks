---
type: entity
project_id: comet-egocentric-motion
arxiv: "2612.25656"
project: https://research.nvidia.com/labs/dair/comet/
tags: [paper, egocentric, human-motion, motion-generation, motion-retargeting, nvidia, stanford]
status: complete
updated: 2026-12-28
summary: "以相机为根的射线–深度运动表示把 3D 手腕与 2D 关键点统一为扩散补全子集，并通过逐特征噪声感知条件化兼顾精确约束与抗抖动精修。"
original: ../../sources/papers/comet-arxiv-2612-25656.md
sources:
  - ../../sources/papers/comet-arxiv-2612-25656.md
  - ../../sources/sites/comet.md
  - ../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md
related:
  - ../concepts/motion-retargeting.md
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/humanoid-locomotion.md
  - ../overview/embodied-ai-year-end-39-projects-technology-map.md
---

# Comet：从第一视角稀疏与噪声观测扩散生长全身动作

[arXiv:2612.25656v1](https://arxiv.org/abs/2612.25656v1) · [NVIDIA 项目页](https://research.nvidia.com/labs/dair/comet/)

## 一句话定义

以相机根「射线–深度」表示统一 3D 手腕轨迹与 2D 身体关键点，并以逐特征扩散噪声级别实现「干净观测硬遵循、噪声检测软精修」的第一视角全身动作补全扩散模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SMPL | Skinned Multi-Person Linear Model | 参数化人体网格与骨架模型 |
| SOMA | Standardized Unified Human Body Model | NVIDIA 固定体型统一参数化人体模型 |
| MPJPE | Mean Per-Joint Position Error | 世界系无对齐每关节平均位置误差（mm） |
| DDIM | Denoising Diffusion Implicit Models | 推理期 100 步加速采样器 |
| CFG | Classifier-Free Guidance | 无分类器引导（权重 2） |

## 核心信息

| 项目 | 说明 |
|------|------|
| 论文标题 | Comet: Growing Full-Body Motion from Egocentric Observations |
| 机构 | 英伟达（NVIDIA）、斯坦福大学（Stanford） |
| 版本 | arXiv:2612.25656v1（2026-12-16） |
| 模型规模 | Comet-B（58M，8 层×512）/ Comet-L（286M，16 层×1024），基于 Kimodo 两阶段 Transformer |
| 开源状态 | `Code · coming soon`（截至 2026-12-28 项目页未列公开仓库） |

## 为什么重要

头戴设备通常已知相机 SLAM 位姿，双手仅在操作时间歇入画，躯干与下肢更难完整观测。若把带抖动的检测结果直接硬约束到生成动作中，抖动会传播到全身并诱发滑步；若仅依赖传统 3 点跟踪（头+双手），又丢掉了画面里偶然出现的膝、脚、肘等 2D 线索。

## 核心原理

1. **相机根射线–深度表示**：把虚拟相机关节设为骨架根节点（SMPL 接头部、SOMA 接眼部），每帧包含根位置/航向、非根关节位置、**单位视线方向 $\mathbf{u}_j$ 与度量深度 $d_j$**、全局 6D 旋转、速度、脚接触标签。3D 手腕提供 $(\mathbf{u},d)$，而 2D 身体关键点（如 ViTPose）仅提供 $\mathbf{u}$ 并留空 $d$，无需独立 2D→3D 提升网络。
2. **掩码插补与逐特征噪声感知条件化**：取代单一全局时间步 $t$，引入特征级时间步图 $\boldsymbol{\tau}\in\mathbb{N}^{N\times D}$ 与双掩码 $\mathbf{M}^c$（干净）、$\mathbf{M}^n$（噪声）：干净观测 $\tau=0$ 在每一步硬覆盖；噪声检测映射为 $0<\tau\le\min(t,\tau_{\max})$（由置信度 $s_{\mathrm{conf}}$ 和抖动 $s_{\mathrm{jitter}}$ 线性标定），去噪时在 $t\ge\tau$ 施加约束、$t<\tau$ 放手由运动先验精修。
3. **三阶段渐进训练**：① 文本→动作预训练（学习通用运动先验）→ ② 干净观测掩码插补微调（丢弃文本条件）→ ③ 渐增 $\tau_{\max}$ 的噪声感知微调。损失包含 $\mathcal{L}_{\mathrm{rec}} + \lambda_{\mathrm{FK}}\mathcal{L}_{\mathrm{FK}} + \lambda_{\mathrm{ray}}\mathcal{L}_{\mathrm{ray}}$（$\lambda_{\mathrm{FK}}=5, \lambda_{\mathrm{ray}}=1$）。

## 流程总览

```mermaid
flowchart TD
  CAM["头戴相机位姿（SLAM）"] --> REP["相机根 Ray-Depth 部分张量 Y"]
  WR["3D 手腕追踪（可选，ray+depth）"] --> REP
  KP["2D 身体关键点（可选，仅 ray）"] --> REP
  CAL["置信度与抖动标定噪声图 τ"] --> DIF["Comet 两阶段扩散去噪器"]
  REP --> DIF
  DIF --> IK["最终样本轻量梯度 IK（仅干净观测）"]
  IK --> OUT["完整世界系 3D 人体/人形骨架动作"]
```

## 源码运行时序图

**不适用**（截至 2026-12-28 官方项目页标注 `Code · coming soon`，无公开仓库）。

## 实验与评测

- **干净模拟观测（Bones Seed / AMASS）**：Comet-B (SMPL) 较 EgoAllo/OmniEgoCap 将 MPJPE 在 Bones Seed 由 100.1–109.2 mm 降至 **81.8 mm**（-18%），在 AMASS 由 69.5–72.7 mm 降至 **38.1 mm**（-45%），滑步减半（~18–25 → 9.37–10.66 cm/s）；Comet-L (SOMA) 在 Bones Seed 仅 **27.8 mm**。叠加 2D 关键点令重投影误差降 50%–80%，MPJPE 再降 2.6–10 mm。
- **真实检测视频（Ego-Exo4D / OmniEgoDB）**：Comet-B (SMPL) 在 Ego-Exo4D 将 MPJPE 由 156.8–164.7 降至 **132.9 mm**（+2D 关键点降至 **122.9 mm**），腕部 jerk 由 196–231 大幅降至 **50 m/s³**；OmniEgoDB 上 jerk 由 271–295 降至 **41 m/s³**，滑步降至 ~7 cm/s。
- **消融**：去掉噪声感知训练后 OmniEgoDB 腕部 jerk 从 43 飙至 307 m/s³；噪声缩放测试（$0.25\times$–$4\times$）变化平滑，表明无需精确噪声真值。

## 与其他工作对比

- 相比 **EgoAllo / OmniEgoCap**：后两者在每步去噪后依赖引导优化强追观测，会将检测抖动直接写入动作且不支持 2D 关键点；Comet 用特征级插补和噪声图在先验与观测间软权衡。
- 相比图像特征条件化方法（如 UniEgoMotion、HMD²）：Comet 仅操作几何观测，解耦图像外观与特定镜头配置，可即插即用任意标定相机与更强检测器。
- 与 [MetHoR](paper-methor.md) 互补：MetHoR 可为 Comet 提供更低深度偏差的 3D 手腕观测。

## 工程实践

- **标注工具定位**：适合作为人形机器人第一视角视频批量补全全身参考动作（human / humanoid skeletons）的离线标注器。
- **超参参考**：10 s@30 fps 片段、EMA、100 步 DDIM、CFG=2、超 10 s 用 MultiDiffusion。

## 局限与风险

- 由于模型只看几何检测不看原图，无法纠正「自身动作合理但存在系统性偏差」的输入（例如腕部深度系统偏移）。
- 尚未显式条件化周围 3D 场景与被操作物体（作者列为未来方向），可能出现穿墙或忽略支撑物接触。
- 代码尚未开源，短期需关注 NVIDIA DAIR 发布进展。

## 结论

**一句话总判：Comet 把「多源异构第一视角观测融合」优雅地规约为统一的射线–深度补全问题，并用逐特征扩散噪声等级解决了「忠实观测」与「去抖先验」的根本矛盾。**

1. **把 2D 关键点当方向约束而非强行 lift**：仅写 $\mathbf{u}_j$ 留空 $d_j$，比先经单目 3D 提升再输入更稳健。
2. **噪声图映射不必完美**：启发式置信度/抖动公式在 $16\times$ 缩放范围仍稳定工作。
3. **文本→动作预训练确有价值**：去掉后 MPJPE 与滑步均明显恶化。
4. **先修好上游腕深**：配合 [MetHoR](paper-methor.md) 这类无 Box Illusion 的手腕检测可减少系统偏差传播。

## 关联页面

- [动作重定向](../concepts/motion-retargeting.md)
- [全身运动跟踪](../methods/whole-body-motion-tracking.md)
- [人形运动控制](../tasks/humanoid-locomotion.md)
- [具身智能年末 39 项目技术地图](../overview/embodied-ai-year-end-39-projects-technology-map.md)

## 参考来源

- [Comet 论文全文归档（arXiv:2612.25656）](../../sources/papers/comet-arxiv-2612-25656.md)
- [Comet 官方项目页归档](../../sources/sites/comet.md)
- [具身智能研究室年末 39 项目盘点](../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 推荐继续阅读

- [Comet arXiv 原文](https://arxiv.org/abs/2612.25656)
- [Comet NVIDIA 项目页](https://research.nvidia.com/labs/dair/comet/)
