---
type: method
tags:
  - world-models
  - video-diffusion
  - dexterous-manipulation
  - egocentric-vision
  - digital-twins
  - computer-vision
status: complete
updated: 2026-12-07
related:
  - ../methods/generative-world-models.md
  - ../concepts/video-as-simulation.md
  - ../tasks/manipulation.md
  - ../tasks/loco-manipulation.md
  - ../methods/genmo.md
  - ../entities/paper-dwm-separating-world-effects.md
  - ../entities/paper-rofacto.md
  - ../overview/world-model-physics-fidelity-outputs.md
sources:
  - ../../sources/papers/dwm_arxiv_2512_17907.md
  - ../../sources/sites/snuvclab-dwm-github-io.md
  - ../../sources/repos/snuvclab_dwm.md
summary: "DWM（Dexterous World Models）在已知静态 3D 场景上，用场景–动作条件视频扩散把第一人称相机轨迹与手部网格轨迹转成可信的交互视频，通过修复模型恒等先验学残差动力学，并以合成精确对齐数据混合固定机位真实视频补全物理真实性。"
original:
  - ../../sources/papers/dwm_arxiv_2512_17907.md
---

# DWM（Dexterous World Models，灵巧世界模型）

> **同名消歧：** 本页是 **Dexterous World Models**（[arXiv:2512.17907](https://arxiv.org/abs/2512.17907)）。另有北京大学 **DWM: Separating World Effects from Actions in Latent World Models**（[arXiv:2607.18715](https://arxiv.org/abs/2607.18715)）——latent 转移上拆分动作无关世界效应，见 [paper-dwm-separating-world-effects](../entities/paper-dwm-separating-world-effects.md)。二者缩写相同，**勿合并**。

**DWM**（Kim 等，CVPR 2026）研究的是：当环境的**静态几何**已经可用（典型来自重建得到的数字孪生），如何用**视频扩散**去预测**灵巧手操作**会在第一人称视频里诱发哪些**物体与场景外观变化**，而不是让模型从零「画」整个场景。

## 一句话定义

**把「沿指定轨迹渲染的静态场景视频」和「同视角手网格视频」喂给视频扩散模型，让它在保留导航一致性的前提下，只补上手–物交互带来的视觉变化。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VAE | Variational Autoencoder | 变分自编码器，学习隐变量生成表示 |
| DiT | Diffusion Transformer | 以 Transformer 为骨干的扩散生成架构 |
| LoRA | Low-Rank Adaptation | 低秩增量微调，低成本适配大模型 |
| GPU | Graphics Processing Unit | 图形处理器，大规模并行仿真训练的算力基础 |
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |

## 为什么重要

- **动作接口对准操纵主因：** 许多视觉世界模型以**相机运动**或粗语义（文本）为条件；日常室内变化的主因往往是**双手接触与物体状态改变**，DWM 把手部几何与运动抬到与静态场景并列的条件里。
- **减轻场景幻觉与动力学纠缠：** 显式提供 \(\mathbf{S}_0\) 的渲染，让生成器专注 \(\Delta\) 动态，而不是同时承担「猜背景长什么样」与「猜物体怎么动」。
- **数据工程可落地：** 用 **TRUMANS** 在仿真里拿到**交互 / 静态 / 手**严格对齐的三元组，再用 **Taste-Rob** 固定机位真实视频 + **HaMeR** 手网格，绕开「真实世界动态第一人称严格配对」的高成本。

## 核心原理

| 模块 | 作用 |
|------|------|
| **条件：静态场景视频** | 沿第一人称相机轨迹 \(\mathcal{C}_{1:F}\) 渲染 \(\Pi(\mathbf{S}_0;\mathcal{C})\)，锁定**空间布局与相机运动**基线。 |
| **条件：手网格视频** | 沿同一 \(\mathcal{C}\) 渲染 \(\Pi(\mathcal{H}_{1:F};\mathcal{C})\)，提供**几何 + 时序**上的精细操纵线索。 |
| **潜空间视频扩散** | VAE 潜变量 + DiT 去噪；条件潜变量在通道维拼接后注入 \(\epsilon_\theta\)。 |
| **全掩码修复初始化** | 利用预训练视频修复模型在「全像素可见」时近似**恒等重建**的性质：先把静态场景视频当**无交互 rollout**，再在手条件下学**残差动力学**，稳定优化并解耦导航与操纵。 |
| **混合训练数据** | 合成：**TRUMANS** 对齐三元组；真实：**Taste-Rob** 首帧复制的伪静态视频 + HaMeR 手序列。 |

### 流程总览

```mermaid
flowchart LR
  S0["静态 3D 场景 S₀\n（重建 / 仿真资产）"]
  C["相机轨迹 𝒞₁:F"]
  H["手轨迹 ℋ₁:F\n（网格或估计）"]
  vstat["静态场景视频\nΠ(S₀;𝒞)"]
  vhand["手网格视频\nΠ(ℋ;𝒞)"]
  dit["潜空间视频扩散\n（DiT + VAE）"]
  vout["交互结果视频\n第一人称"]

  S0 --> vstat
  C --> vstat
  C --> vhand
  H --> vhand
  vstat --> dit
  vhand --> dit
  dit --> vout
```

## 主要技术路线

- **显式静态场景条件：** 不把场景几何交给扩散「从头想象」，而是用 \(\Pi(\mathbf{S}_0;\mathcal{C})\) 提供布局与外观锚点，动力学专注残差。
- **手网格作为动作载体：** 相对语言或稀疏关节角，手部网格序列同时编码接触几何与时序，适合细粒度操纵条件。
- **修复式恒等先验：** 以全掩码视频修复权重初始化，把无交互的静态渲染当基轨迹，再注入手驱动的 \(\Delta\) 视觉变化。
- **合成精确对齐 + 真实固定机位混合：** TRUMANS 提供同轨迹三元组；Taste-Rob + HaMeR 用固定相机近似配对，换真实材质与动力学多样性。

## 工程实践（官方代码，2026-04 开源）

| 项 | 要点 |
|----|------|
| **仓库** | [snuvclab/dwm](https://github.com/snuvclab/dwm) — 2026-04-03 发布 CogVideoX 与 **WAN** 两套实现 |
| **训练骨干** | **CogVideoX-5B + LoRA**；static / hand 潜变量在通道维与噪声 latent 拼接后送入 DiT |
| **初始化** | **VideoX-Fun** 全掩码视频修复权重 → 对应上文「静态场景视频作恒等基线、手条件学残差」 |
| **数据目录** | 每样本需 `videos`（交互）、`videos_static`、`videos_hands` 及可选 prompt / 预编码 latent 子目录；划分清单见 `dataset_files/trumans_*.txt`、`taste_rob_*.txt` |
| **算力** | 默认 5B 训练通常需 **~80 GB** GPU |

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as Wan inference CLI
  participant B as 模型与条件配置
  participant C as 视频推理管线
  participant D as 视频输出
  A->>B: 加载检查点及条件输入
  A->>C: 装配指定推断模式
  C->>C: 按条件生成时序帧
  C->>A: 返回生成序列
  A->>D: 保存输出供检查
```

以 DWM 发布的 Wan 分支为例。

> 核对依据（2026-12-07）：[`snuvclab/dwm@19de79b8`](https://github.com/snuvclab/dwm/tree/19de79b879e662a133761e9f9afb60d4d92a618c) 的 [`README.md`](https://github.com/snuvclab/dwm/blob/19de79b879e662a133761e9f9afb60d4d92a618c/README.md)、[`train.py`](https://github.com/snuvclab/dwm/blob/19de79b879e662a133761e9f9afb60d4d92a618c/train.py)、[`training/wan/inference.py`](https://github.com/snuvclab/dwm/blob/19de79b879e662a133761e9f9afb60d4d92a618c/training/wan/inference.py)。

## 常见误区或局限

- **误区：DWM 是通用「文生世界」。** 论文强调已知 \(\mathbf{S}_0\) 与显式手条件；开放词汇语义更多通过**文本提示**提供辅助，而非单独依赖语言描述手形。
- **误区：固定机位真实段与合成段在分布上完全一致。** Taste-Rob 分支用**首帧复制**伪造静态视频，**没有真实相机运动**； gains 是真实材质与动力学，代价是与合成分支的**相机运动条件分布不一致**，需要靠模型与损失容忍这种混合。
- **局限：** 像素视频_rollout 仍缺乏力/触觉闭环；论文另述的「模拟若干候选动作再打分」属于**粗粒度视觉规划/评估**，不等同于毫秒级关节伺服。

## 关联页面

- [Generative World Models（生成式世界模型）](./generative-world-models.md)
- [Video-as-Simulation（视频即仿真）](../concepts/video-as-simulation.md)
- [Manipulation（操作任务）](../tasks/manipulation.md)
- [Loco-Manipulation（移动操作）](../tasks/loco-manipulation.md)
- [GENMO（人体运动估计与生成）](./genmo.md) — 与手/身体网格条件化生成相邻（DWM 侧重场景交互视频）。
- [Rofacto](../entities/paper-rofacto.md) — 同实验室后续：渲 **名义轨迹**（非 logged 实现状态）作动作接口（arXiv:2607.22535）。

## 推荐继续阅读

- Kim, B., et al. (2026). *Dexterous World Models* — [arXiv:2512.17907](https://arxiv.org/abs/2512.17907)（全文与实验细节）。
- TRUMANS 项目页：<https://jnnan.github.io/trumans/>（合成人类–场景交互数据来源）。
- Taste-Rob：<https://taste-rob.github.io/>（固定机位真实交互视频来源）。
- HaMeR：<https://geopavlakos.github.io/hamer/>（真实视频上手网格条件构造）。

## 参考来源

- [DWM 论文摘录（arXiv:2512.17907）](../../sources/papers/dwm_arxiv_2512_17907.md)
- [DWM 项目页（snuvclab.github.io）](../../sources/sites/snuvclab-dwm-github-io.md)
- [snuvclab/dwm 代码仓库](../../sources/repos/snuvclab_dwm.md)
