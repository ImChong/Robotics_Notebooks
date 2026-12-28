---
type: entity
project_id: act-by-drawing
arxiv: "2612.32223"
tags: [paper, world-action-models, video-generation, manipulation, bimanual, cross-embodiment, pku, galbot, ustc, hku, casia, zgca]
status: complete
updated: 2026-12-28
summary: "把机器人本体状态与未来 6-DoF 末端动作画成三带宽规范化 Action Panel 拼入视频画布，零动作头纯视频损失统一 9 个异构数据集，LIBERO-Plus 达 88.1%、Franka 75.8%、Galbot 58.3%。"
original: ../../sources/papers/act-by-drawing-arxiv-2612-32223.md
sources:
  - ../../sources/papers/act-by-drawing-arxiv-2612-32223.md
  - ../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md
related:
  - ../concepts/world-action-models.md
  - ../methods/generative-world-models.md
  - ../tasks/bimanual-manipulation.md
  - ../methods/vla.md
  - ../overview/embodied-ai-year-end-39-projects-technology-map.md
---

# Act by Drawing：把机器人动作画成像素的纯视频世界动作模型

[arXiv:2612.32223v1](https://arxiv.org/abs/2612.32223)

## 一句话定义

通过将本体状态与未来 6-DoF 末端位姿/夹爪开合编码为对齐 VAE/DiT patch 网格的三带宽像素瓦片（`Action Panel`），在不改动预训练视频生成器、不加动作头与非视觉损失的前提下实现跨本体纯视频控制。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 联合预测未来视频与机器人动作的模型 |
| VAE | Variational Autoencoder | 视频生成模型的有损潜空间编解码器 |
| SVD | Singular Value Decomposition | 姿态带加权正交 Procrustes 闭式旋转解码 |
| DiT | Diffusion Transformer | 视频扩散骨干（Wan2.2-5B / FLUX 3） |
| TCP | Tool Center Point | 规范化机器人坐标系下的末端执行器位姿 |

## 核心信息

| 项目 | 说明 |
|------|------|
| 论文标题 | Act by Drawing: Robot Actions as Pixels for World Action Models |
| 机构 | 北京大学（PKU）、银河通用（Galbot）、中国科学技术大学（USTC）、香港大学（HKU）、中国科学院自动化研究所（CASIA）、中关村人工智能研究院（ZGCA） |
| 版本 | arXiv:2612.32223v1（2026-12-19） |
| 骨干 / 数据 | Wan2.2-5B（另测 FLUX 3）；9 个异构数据集共 4,243 h（单臂/双臂/手持统一表示） |
| 开源状态 | 截至 2026-12-28 原文未列项目页或公开仓库 |

## 为什么重要

现有 WAM 在具身后训练阶段普遍外挂独立动作头或非视觉动作 token，破坏了与视频预训练的模态一致性，既引入未预训练参数，又将策略绑定在特定机器人的动作维度上，阻碍异构数据共训。

## 核心原理

1. **纯视频画布（Action Panel）**：条件帧把实测本体位姿渲染为瓦片 $\mathcal{R}(\mathbf{s}_n)$，预测帧渲染目标动作 $\mathcal{R}(\mathbf{a}_{t+k})$，与多视角相机画面拼成同一 RGB 画布，完全复用原视频流匹配损失 $\mathcal{L}_{\mathrm{video}}$；双臂使用上下叠放的两个半高子面板。
2. **抗压缩三带宽设计**（Wan2.2-5B 占位 $128\times160$，带高 $32/64/32$ 对齐 $32\times32$ patch）：
   - **姿态带（$\mathbf{R}_k\in\mathrm{SO}(3)$）**：虚拟针孔射线经 $\mathbf{R}_k$ 旋转着 RGB，解码采用 Huber 加权正交 Procrustes（SVD）。
   - **位置带（$\mathbf{p}_k\in\mathbb{R}^3$）**：R/G/B 通道分别渲染宽 1D 水平高斯峰，解码取行中值 + 软 $L_1$ 曲线拟合，天然抗模糊与亮度偏移。
   - **夹爪带（$g_k\in[0,1]$）**：灰度水平 Sigmoid 阶跃，解码为 1D 鲁棒拟合。
3. **内置置信度门控**：超定几何拟合残差超阈值的生成帧自动判无效跳过；跨 9 数据集 Wan2.2 VAE 往返误差仅 **1.1–4.3 mm**、**0.6°–2.0°**、夹爪 $\le 0.002$。

## 流程总览

```mermaid
flowchart TD
  STATE["实测本体 6-DoF + 夹爪 + 多视角 RGB"] --> REND["确定性渲染器 R → 三带宽 Action Panel"]
  REND --> CANVAS["拼合 RGB 画布 Ĩ_t + 文本指令"]
  CANVAS --> VID["未修改视频骨干（Wan2.2-5B / FLUX 3，纯视频损失）"]
  VID --> GEN["预测未来视角帧 + 未来 Action Panel"]
  GEN --> DEC["闭式解码器 D：Procrustes / 软 L1 高斯 / Sigmoid + 残差门控"]
  DEC --> CTRL["IK / OSC 跟踪执行"]
```

## 源码运行时序图

**不适用**（截至 2026-12-28 原文未公布项目页或开源仓库）。

## 实验与评测

- **LIBERO-Plus（1,003 标准切片）**：panel-only **88.1%**（全量 10,030 任务 88.3%），领先同骨干 OpenWAM 81.7%（+6.4）、Cosmos Policy 86.1%、$\pi_{0.5}$ 85.6%、VPP2 84.0%、Fast-WAM 71.7%。
- **真机评测（每任务 20 次）**：
  - **Franka 单臂（6 任务）**：均值 **75.8%**（OpenWAM 61.7%、$\pi_{0.5}$ 43.3%、Fast-WAM 25.8%）；其中抽纸/叠盘 100%，键盘按键较 OpenWAM +30 pp。
  - **Galbot 双臂（3 任务）**：均值 **58.3%**（OpenWAM 30.0%、$\pi_{0.5}$ 16.7%）；递面包 100%（+55 pp），空气炸锅 65%，扫地仍低（10%）。
- **设计消融（全量 10,030 任务原始提示）**：纯面板 72.0%（Noise 60.1%、Camera 38.1%）全面击败 OpenWAM Token-Only（69.1%，Noise 39.5%）和联合监督版（68.4%–68.6%）。视角对齐的 Camera-Aligned 在相机扰动下暴跌至 **2.9%**，静态基座系比相对位置高 +4.0 pp。
- **FLUX 3 留出技能迁移（401 回合，220 留出）**：panel-only 成功率约为原生 action token 两倍（Full 101 vs 48）；未见过 `place-on-object` 的 P-VNear 在留出任务成功 **51/220**，反超见过全量数据的 T-Full（22/220）。

## 与其他工作对比

- 相比 [WAIM](paper-waim.md) / Action Images：后两者将 2D 关键点/坐标轴投影到相机图像平面，视角偏移会放大 3D 误差；本方法将位姿画在**独立规范化基座系瓦片**内，相机扰动下轨迹抖动小 $2.5\times$。
- 相比 **OpenWAM**：同骨干同数据下，省掉动作头反而提升视觉噪声鲁棒性（+20.6 pp）与异构迁移能力。

## 工程实践

- 注意力分析显示三带宽自发解耦（同带跨帧注意力 42–49%，跨带仅 2–11%），且变化量大的带宽会自发把注意力转向未来帧与腕部视图。
- 面板必须对齐视频骨干的 patch 网格（如 DiT $32\times32$），否则 VAE 下采样与 patch 切分会导致带间串扰。

## 局限与风险

- 条件帧画「实测状态」而预测帧画「指令目标」，接触/跟踪滞后时存在语义间隙；Galbot 等仅记录实测状态的数据会让模型学到「实际停在哪」而非「目标发了啥」。
- 不编码力/触觉信号，扫地等长程富接触任务成功率仍 $\le 10\%$。
- 依赖各本体准确运动学与一致基座系，肘/躯干/灵巧手需扩展面板；多数对比仅单随机种子。

## 结论

**一句话总判：视频预训练先验最怕「换模态」；把 6-DoF 末端动作画成抗压缩的规范化三带宽像素，零动作头反而打赢专门设计的动作专家并把留出技能迁移翻倍。**

1. **规范化瓦片胜过图像平面投影**：相机扰动下 38.1% vs 2.9%，稳健性源于基座系解耦而非仅看对物体。
2. **「宽连续波形」比「细几何线框」好去噪**：高斯峰/射线场比正交坐标轴图标高出 +4.5 pp（相机扰动）。
3. **关注指令 vs 实测标签一致性**：部署闭环前先确认训练数据记录的是 target 还是 measured。

## 关联页面

- [世界–动作模型](../concepts/world-action-models.md)
- [生成式世界模型](../methods/generative-world-models.md)
- [双臂操作](../tasks/bimanual-manipulation.md)
- [VLA](../methods/vla.md)
- [具身智能年末 39 项目技术地图](../overview/embodied-ai-year-end-39-projects-technology-map.md)

## 参考来源

- [Act by Drawing 论文全文归档（arXiv:2612.32223）](../../sources/papers/act-by-drawing-arxiv-2612-32223.md)
- [具身智能研究室年末 39 项目盘点](../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 推荐继续阅读

- [Act by Drawing arXiv 原文](https://arxiv.org/abs/2612.32223)
