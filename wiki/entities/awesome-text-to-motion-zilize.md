---

type: entity
tags: [repo, curated-list, text-to-motion, human-motion, smpl, dataset, survey, linux-foundation]
status: complete
updated: 2026-12-11
related:
  - ../methods/diffusion-motion-generation.md
  - ../methods/hy-motion-1.md
  - ../methods/dart-control.md
  - ../methods/genmo.md
  - ../methods/motion-retargeting-gmr.md
  - ../methods/skeleton-action-recognition.md
  - ./paper-molingo.md
  - ./paper-notebook-humanml3d.md
sources:
  - ../../sources/repos/zilize-awesome-text-to-motion.md
original:
  - ../../sources/repos/zilize-awesome-text-to-motion.md
summary: "Zilize 维护的 awesome-text-to-motion：文本驱动单人人体运动生成的综述、数据集与模型精选清单（截至 2026-11-20 共收录 189 条元数据），配套 GitHub Pages 交互可视化；范围刻意排除人–物/场景交互，便于与机器人重定向与控制文献对照阅读。"
---

# Awesome Text-to-Motion（Zilize 精选集）

**Awesome Text-to-Motion**（GitHub 仓名 `awesome-text-to-motion`）是一份 **文本驱动人体运动生成** 的 curated 列表：按 **Surveys / Datasets / Models** 组织条目，元数据维护在 `data/arxiv.csv` 与 `data/without-arxiv.json`，并通过 [项目主页](https://zilize.github.io/awesome-text-to-motion/) 提供 **Plotly 交互图与统计视图**。

## 一句话定义

面向 **单人、无 HOI** 设定的人体 **文本→3D 运动** 文献与资源的 **可筛选索引入口**（与 broader 交互式人体运动生成综述互补）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| HOI | Human–Object Interaction | 人与物体接触交互的技能场景 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| SMPL | Skinned Multi-Person Linear Model | 常见人体参数化模型与重定向源 |
| Retargeting | Motion Retargeting | 将人体/动物动作映射到目标机器人骨架 |
| LLM | Large Language Model | 大语言模型，常作高层任务/语言接口 |
| DiT | Diffusion Transformer | 以 Transformer 为骨干的扩散生成架构 |
| GMR | General Motion Retargeting | 把人体/视频动作重定向为机器人可执行参考 |

## 为什么重要

- **降低检索成本**：HumanML3D、Motion-X、KIT-ML 等基准与 GENMO、MotionGPT 系列等模型在同一套标签体系下并列，适合快速建立子领域地图。
- **边界清晰**：README 明确聚焦 **single-person** 且 **不含 human-object / scene interaction**，与机器人侧常关心的 **接触、搬运、场景几何** 任务形成自然对照，避免把两类问题混读。
- **与 Sim2Real 接口相邻**：人体 SMPL 系轨迹常作为 [Motion Retargeting](../methods/motion-retargeting-gmr.md) 的上游；本列表有助于定位「高质量文本条件人体先验」来自哪条研究线。

## 核心原理

该仓库采用**结构化 CSV/JSON 数据驱动 + 静态站点生成**的组织方式（截至 2026-11-20 核查 `data/arxiv.csv` 共 179 条、`data/without-arxiv.json` 共 10 条，合计 189 条记录；类别标签可重叠，其中 `survey=4`、`dataset=29`、`model=178`）：

| 区块 | 内容侧重 | 代表字段 / 锚点 |
|------|-----------|------------------|
| Surveys | 生成范式总览、多模态 LLM 路线、文本驱动综述与 TPAMI 长综述 | `survey` 标记、`backbone_tags` |
| Datasets | 从经典 HumanML3D / KIT-ML 到 MotionMillion、SnapMoGen、FineMotion 等 | `dataset` 标记、数据集链接 |
| Models | 扩散、自回归、流匹配、检索增强、偏好对齐等实现条目 | `approach_tags`、`page`、`repo` |

## 源码运行时序图

**不适用**。该清单按论文、数据集和模型导航。仓内脚本生成策展数据与 README，动作生成训练和推理由被链接项目实现。

> 核对依据（2026-12-07）：[`Zilize/awesome-text-to-motion@1702d9a5`](https://github.com/Zilize/awesome-text-to-motion/tree/1702d9a5e5f1194a13938e492e7e33a78e76db01) 的 [`README.md`](https://github.com/Zilize/awesome-text-to-motion/blob/1702d9a5e5f1194a13938e492e7e33a78e76db01/README.md)。

## 工程实践

- **按结构化元数据批量检索**：克隆仓库后可直接读取 `data/arxiv.csv` 与 `data/without-arxiv.json`，按 `backbone_tags`（如 Diffusion、Transformer、VQ-VAE）和 `approach_tags` 过滤候选方法，比手动翻 README 更高效。
- **配合本库知识地图跳转**：将仓库中的单人动作先验当作上游素材索引，再结合本库的 [GMR](../methods/motion-retargeting-gmr.md) 与 [Whole-Body Control](../concepts/whole-body-control.md) 评估物理落地成本。

## 机制与架构图

```mermaid
flowchart LR
  Meta["结构化元数据（data/arxiv.csv + data/without-arxiv.json）"] --> Tags["多维标签索引（Surveys / Datasets / Models + backbone_tags / approach_tags）"]
  Tags --> Site["GitHub Pages（Plotly 交互图表与统计视图）"]
  Tags --> Prior["单人、无 HOI 文本到 3D 运动先验（SMPL 等）"]
  Prior -->|"机器人下游落地"| Retarget["GMR 动作重定向 + WBC 动力学与接触验证"]
```

## 局限与风险

- **非机器人控制论文库**：条目主体在 **计算机视觉 / 图形学** 语境下的 3D 人体运动，且明确排除人–物/场景接触交互，落地到人形控制需额外补足动力学约束、平衡与执行器限制。
- **清单滞后与标签稀疏**：任何 awesome 列表都依赖 PR 更新，部分字段（如 `page`、`repo`）以提交时刻快照为准；重要结论需回到对应 arXiv 论文或官方仓库复核。

## 关联页面

- [Diffusion-based Motion Generation](../methods/diffusion-motion-generation.md) — 机器人域扩散轨迹生成；可与人体 T2M 扩散方法对照
- [HY-Motion 1.0](../methods/hy-motion-1.md) — 腾讯混元开源的十亿级 DiT+流匹配文本→SMPL-H 运动系列（arXiv:2512.23464）
- [MoLingo](./paper-molingo.md) — 语义对齐连续 latent + 掩码自回归 rectified flow（CVPR 2026；HumanML3D SOTA）
- [DART（DartControl）](../methods/dart-control.md) — 自回归原语潜扩散 + 在线文本流与空间控制（ICLR 2025）
- [GENMO（统一人体运动估计与生成）](../methods/genmo.md) — 本列表收录的代表性人体扩散「通才」模型（GEM 发布名）
- [Möbius｜统一动作语言模型](./paper-mobius-motion-language.md) — 统一动作理解、生成与编辑的多模态模型（arXiv:2611.05279，草稿）
- [General Motion Retargeting（GMR）](../methods/motion-retargeting-gmr.md) — 人体运动→机器人骨架的常见工程落点
- [HumanML3D](./paper-notebook-humanml3d.md) — 主流文本–运动数据集与评测锚点
- [UniMate（跨拓扑 rig 动画）](./paper-unimate.md) — 非 SMPL 模板、任意骨骼 + 文本的 SIGGRAPH Asia 2026 基础模型（已开源）
- [Skeleton-based Action Recognition](../methods/skeleton-action-recognition.md) — HumanML3D 等在识别/异构基准中的使用语境

## 参考来源

- [sources/repos/zilize-awesome-text-to-motion.md](../../sources/repos/zilize-awesome-text-to-motion.md)

## 推荐继续阅读

- [Awesome Text-to Motion 项目主页（交互图表）](https://zilize.github.io/awesome-text-to-motion/)
- [GitHub 仓库 README（Surveys/Datasets/Models 全文）](https://github.com/Zilize/awesome-text-to-motion/blob/master/README.md)
- [Text-driven Motion Generation: Overview, Challenges and Directions](https://arxiv.org/abs/2505.09379)（列表内综述示例）
