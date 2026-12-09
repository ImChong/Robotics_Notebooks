---
type: comparison
title: 人形参考运动与操作数据集选型（AMASS / LAFAN1 / OMOMO / PHUMA / BONES-SEED 等）
tags: [dataset, comparison, motion-retargeting, humanoid, mocap, unitree-g1, martial-arts]
summary: "常用人形数据源的表示、任务域、是否预重定向与典型下游对照；含 HiPHI 高精度 HOI、KungFuAthlete 高动态与 EgoHTR 人–场景扩展。"
updated: 2026-12-09
status: complete
related:
  - ../concepts/motion-retargeting.md
  - ../entities/paper-hiphi.md
  - ../entities/amass.md
  - ../entities/lafan1-dataset.md
  - ../entities/bones-seed.md
  - ../entities/omomo-dataset.md
  - ../entities/dataset-bfm-phuma.md
  - ../entities/humanoid-everyday-dataset.md
  - ../entities/grail-locomanipulation-dataset.md
  - ../entities/paper-kungfuathlete-humanoid-martial-arts-tracking.md
  - ../entities/paper-egohtr.md
  - ../entities/exercises-dataset.md
  - ../entities/paper-humantracker.md
  - ../entities/paper-humaps4d.md
original:
  - ../../sources/papers/humanoid_ref_motion_datasets_phuma_reading_arxiv_2510_26236_hrmd.md
sources:
  - ../../sources/papers/hiphi_arxiv_2608_16222.md
  - ../../sources/sites/amass-dataset.md
  - ../../sources/repos/ubisoft-laforge-animation-dataset.md
  - ../../sources/datasets/bones-seed.md
  - ../../sources/sites/bones-studio-seed.md
  - ../../sources/repos/omomo_release.md
  - ../../sources/repos/phuma.md
  - ../../sources/sites/humanoideveryday.md
  - ../../sources/papers/kung_fu_athlete_bot.md
  - ../../sources/papers/egohtr_arxiv_2607_13472.md
  - ../../sources/sites/egohtr-dataset-huggingface.md
  - ../../sources/repos/exercises-dataset.md
  - ../../sources/papers/humantracker_arxiv_2608_13555.md
  - ../../sources/papers/humaps4d_cvpr_2026.md
---

# 人形参考运动与操作数据集选型

> **对比问题**：做 humanoid motion tracking、loco-manipulation 或开放世界操作时，**AMASS、LaFAN1、OMOMO、PHUMA、Humanoid Everyday** 各解决什么缺口、能否直接训练、工程摩擦在哪？

## 一句话定义

本页是人形参考运动 / 操作数据集的**选型对照**：按表示、任务域、是否已重定向、许可与下游，帮你在 AMASS、LaFAN1、OMOMO、PHUMA、HiPHI、Humanoid Everyday 等之间决定“用哪份、要补哪几步”。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MoCap | Motion Capture | 动作捕捉，参考动作与演示数据的主要来源 |
| SMPL | Skinned Multi-Person Linear Model | 常见人体参数化模型与重定向源 |
| HOI | Human-Object Interaction | 人–物交互，操纵与接触丰富任务 |
| G1 | Unitree G1 Humanoid | 宇树教育科研人形实验平台 |
| WBT | Whole-Body Tracking | 全身关节/根轨迹跟踪类 RL 任务 |
| BFM | Behavior Foundation Model | 大规模行为数据预训练的可复用全身行为先验 |

## 为什么重要

参考运动是 WBT / AMP / 模仿学习的训练输入，其规模与物理可信度直接决定策略上限。PHUMA 原文在同一跟踪设置下（G1，成功率阈值 0.15 m）给出：LaFAN1（2.4 h）46.1%、AMASS（20.9 h）76.2%、Humanoid-X（231.4 h）50.6%、PHUMA（73.0 h）92.7%——**规模与质量缺一不可**；这正是不能只按“小时数”选数据集的原因。

## 核心原理：选型的三个判据

1. **是否已落在机器人形态**：人体 MoCap（AMASS / LaFAN1 / OMOMO / HiPHI）必须重定向；PHUMA 已 PhySINK 重定向；Humanoid Everyday 本身是机器人数据。
2. **物理可信度**：PHUMA 论文将视频来源的伪影归为悬浮、穿地、脚滑、关节越限；其策展（根 jerk、足接触、骨盆高度、支撑域距离过滤）把 Humanoid-X 过滤到约 27.1%，62 h 过滤集的成功率（87.0）高于 231 h 未过滤集（50.6）。
3. **重定向质量**：同一份 AMASS 经 PhySINK / SINK / GMR / IK 重定向，成功率依次为 79.5 / 76.2 / 61.7 / 52.8；作者结论是运动保真优先，达到阈值后其他伪影收益递减。

> 以上数字来自 PHUMA 论文（[通读归档](../../sources/papers/humanoid_ref_motion_datasets_phuma_reading_arxiv_2510_26236_hrmd.md)）；其余数据集的数字沿用本页各小节与实体页，未在该归档中逐一核对。

## 一句话结论

| 数据集 | 一句话 |
|--------|--------|
| [AMASS](../entities/amass.md) | 最大宗 **SMPL 人体 MoCap 元库**；tracking 前必重定向 |
| [LaFAN1](../entities/lafan1-dataset.md) | 小规模高质量 **BVH 棚拍**；recovery / 步态基准；**NC-ND** 许可敏感 |
| [HiPHI](../entities/paper-hiphi.md) | **高精度光学动捕 + 同步 HOI**；617.5 h 含镜像；需重定向与申请数据访问 |
| [OMOMO](../entities/omomo-dataset.md) | **人–物交互** MoCap；loco-manipulation 重定向源 |
| [PHUMA](../entities/dataset-bfm-phuma.md) | **已 PhySINK 重定向到 G1/H1-2** 的 73 h locomotion；宇树友好 |
| [Humanoid Everyday](../entities/humanoid-everyday-dataset.md) | **真机人形操作** 多模态集；非 MoCap 参考库 |
| [BONES-SEED](../entities/bones-seed.md) | **142,220 段 / 约 288 小时**多类 MoCap 动作；带语言标注，含 SOMA 与 G1 轨迹；访问受许可门控 |
| [KungFuAthlete](../entities/paper-kungfuathlete-humanoid-martial-arts-tracking.md) | **武术高动态** 视频→GVHMR→GMR；Jump 子集动力学上界；Ground ready |
| [EgoHTR](../entities/paper-egohtr.md) | **rough-terrain 人–场景 4D**（Aria+IMU 服+扫描）；感知 locomotion 参考；**HF 数据已发布**（~719 GB），代码待发布 |
| [HumanTracker](../entities/paper-humantracker.md) | **153 h / 25K 四族光学评测集 + HumanScore**；GMR→29-DoF；**数据待发布**，评测代码已开 |
| [HUMAPS-4D](../entities/paper-humaps4d.md) | **可穿戴生物力学 4D**（MoCap+RGB+sEMG+足底）；隐私友好姿态/动作识别；**DUA 数据、无代码** |

## 扩展：高精度运动与同步物体（HiPHI）

| 维度 | HiPHI |
|------|-------|
| **表示** | 55 关节 BVH + 同步物体位姿 CSV + OBJ 网格 + Frame–LU / 语言元数据 |
| **规模口径** | 发布 617.5 h / 200.1M 帧，含镜像；原始采集约 308.7 h；HOI 发布量 245.7 h |
| **采集** | 90 Hz 光学动捕，132 名表演者；单人、棚拍 |
| **预重定向** | 否；人体/物体需共同变换，检查机器人与物体接触可行性 |
| **开放与许可** | HF 已发布但需申请；非商业研究许可；GitHub Viewer 已开放，未找到完整策略训练部署代码 |
| **选型提示** | 大规模人体参考 + 搬运/推拉等同步交互 → [HiPHI](../entities/paper-hiphi.md)；若要现成 G1/H1-2 参考 → PHUMA |

## 扩展：可穿戴生物力学（HUMAPS-4D）

| 维度 | HUMAPS-4D |
|------|-----------|
| **来源** | 棚拍多模态同步采集（Qualisys + Moticon 鞋垫 + sEMG） |
| **规模** | 32 被试 / 30 动作 / 14 h；>5.76M 同步帧 |
| **独特模态** | 足底压力 + 16 路 sEMG/IMU + 三层语义语言标注 |
| **预重定向** | 否（人体 MoCap，非机器人关节空间） |
| **典型下游** | 鞋垫动作识别、足底→上身 3D 姿态、语义运动分割 |
| **选型提示** | 研究 **稀疏可穿戴→全身状态** 或隐私友好人体感知 → 读本页；要机器人 tracking 参考库 → 仍选 PHUMA/AMASS |

## 扩展：高动态极限（KungFuAthlete）

| 维度 | KungFuAthlete |
|------|---------------|
| **来源** | 国家级运动员 **日常训练视频**（非棚拍 MoCap） |
| **规模** | 848 样本（197 视频 / 1,726 子片段后过滤） |
| **子集** | **Ground**（~84% 日常训练）；**Jump**（空翻、旋子，动力学显著高于 LAFAN1/PHUMA/AMASS） |
| **管线** | GVHMR → GMR → **根高度抛物线校正** + SG 平滑 |
| **预重定向** | 论文管线输出机器人参考；Jump 子集仍 minor imperfections |
| **典型下游** | FastSAC **tracking+recovery** 单策略；Unitree G1 真机 |
| **选型提示** | 要 **push WBT 动力学上界** 或武术域 → 优先 Jump/Ground 对照实验；要稳定 locomotion 库 → 仍选 PHUMA/AMASS |

## 对照表

| 维度 | AMASS | LaFAN1 | OMOMO | PHUMA | Humanoid Everyday |
|------|-------|--------|-------|-------|-------------------|
| **主体** | 人体 | 人体 | 人体 + 物体 | **机器人（G1/H1-2）** | **人形机器人** |
| **表示** | SMPL 参数 | BVH 骨架 | SMPL-H + 物体运动 | `root_*` + `dof_pos` | RGB-D-LiDAR-触觉+语言 |
| **规模量级** | 40+ h / 11k+ 动作 | ~4.6 h / 77 序列 | ~10 h / 15 物体 | ~73 h / 76k clips | 10.3k 轨迹 / 3M+ 帧 |
| **任务侧重** | 通用 locomotion / 风格 | 行走·恢复·舞蹈 | **操纵 / HOI** | **物理可信 locomotion** | **开放世界操作** |
| **预重定向** | 否 | 否 | 否 | **是（G1/H1-2）** | 不适用（已是机器人） |
| **典型下游** | AMP、GMT、BFM 蒸馏 | wbc_fsm、SD-AMP、SPRINT | OmniRetarget、ResMimic | ProtoMotions、LIMMT、BeyondMimic | VLA / 操作模仿、云端评测 |
| **许可注意** | 站点注册 | **CC BY-NC-ND** | SMPL 链条 | HF + 代码 LICENSE | 以项目页为准 |

## 选型决策（简图）

```mermaid
flowchart TD
  start[我需要什么数据?]
  start --> q1{目标是全身 tracking<br/>且不想从零重定向?}
  q1 -->|是 · G1/H1-2| phuma[PHUMA]
  q1 -->|否 · 要最大人体分布| amass[AMASS]
  start --> q2{要物体交互 / 搬运?}
  q2 -->|是| omomo[OMOMO → 重定向]
  q2 -->|否| q3{要小集 benchmark<br/>含 recovery?}
  q3 -->|是| lafan[LaFAN1]
  q3 -->|否| amass
  start --> q4{要真机操作 / loco-manip<br/>多模态学习?}
  q4 -->|是| he[Humanoid Everyday]
  start --> q5{要武术 / 空翻<br/>极高动态上界?}
  q5 -->|是| kfa[KungFuAthlete Jump/Ground]
  start --> q6{要 rough-terrain<br/>人–场景对齐演示?}
  q6 -->|是| egohtr[EgoHTR HF 已发布]
  start --> q7{要按失败机制分族<br/>评已有 tracker?}
  q7 -->|是| ht[HumanTracker 数据待发布]
```

## 组合使用（常见管线）

1. **大规模 tracking**：AMASS（或 PHUMA 若接受其策展分布）→ GMR / PhySINK → WBT → sim2real。
2. **交互 loco-manipulation**：OMOMO（+ 自采 MoCap）→ [OmniRetarget](../entities/paper-hrl-stack-03-omniretarget.md) → G1 `qpos` → RL。
3. **轻量 recovery 原型**：LaFAN1 子集 → 重定向 → 单策略走/跑/起身（见 [SD-AMP](../entities/paper-unified-walk-run-recovery-sdamp.md)）。
4. **操作策略（非参考轨迹）**：Humanoid Everyday 真机轨迹 → 模仿 / VLA；与 MoCap 库 **互补而非替代**。
5. **全合成 G1 loco-manip 参考**：[GRAIL Dataset](../entities/grail-locomanipulation-dataset.md) 直接提供 post-SONIC 物理可行 `robot/` + `objects/` 轨迹，适合 tracker / IL / 视觉策略数据混合。
6. **粗糙地形场景对齐人演示**：[EgoHTR](../entities/paper-egohtr.md)（[HF 数据已发布](https://huggingface.co/datasets/leggedrobotics/egohtr)）→ OmniRetarget/GMR → 高度图条件 mimic；适合 foothold-critical 踏石/梁/废墟，**非** AMASS 规模替代。

7. **高精度大规模人体与交互参考**：[HiPHI](../entities/paper-hiphi.md) → 人体/物体同步预处理 → 重定向 → 物理跟踪；以原始时长统计训练预算，人体和物体误差分开报告。

8. **G1 全身遥操作与能力评测：** [LocoMan](../entities/paper-locoman-humanoid-benchmark.md) 以 14,510 条仿真人形遥操作轨迹覆盖 121 项任务；适合对照 GRAIL 的合成轨迹与真机演示数据。官方代码与数据仍待发布。

## 四段衔接：数据来源 → 质量评估 → 重定向 → 策略输入

本表只解决端到端链路的**第一段（数据来源）**。把视角拉远，一份参考运动要变成 RL/IL 能消费的训练输入，需要顺次过四道关：

| 段 | 视角 | 本表五集如何落位 | 主页面 |
|----|------|----------------|--------|
| ① 数据来源 | 选 MoCap / 视频 / 真机执行数据 | 上方对照表与决策树 | 本页 |
| ② 质量评估 | 物理可行性 / 接触一致性 / 形态差距 / 规模多样性 四轴体检 | AMASS 弱物理、PHUMA 已过滤、Humanoid Everyday 已消除形态差距 | [Motion Data Quality](../concepts/motion-data-quality.md) |
| ③ 重定向 | 形态差距大则几何映射 + 动力学一致化，差距可忽略则跳过 | AMASS/LaFAN1/OMOMO 必重定向；PHUMA 预重定向；Humanoid Everyday 免重定向 | [Motion Retargeting](../concepts/motion-retargeting.md) |
| ④ 策略输入 | 喂给 WBT / AMP / IL / VLA 的最终训练数据 | 见对照表「典型下游」行 | [人形训练数据管线选型指南](../queries/humanoid-training-data-pipeline.md) |

> 衔接判据由**第②段**给出：[四质量轴](../concepts/motion-data-quality.md) 按 **形态差距 → 接触 → 物理 → 规模** 顺序体检，决定第③段重定向**要不要做、要补几层**——这也是为什么 PHUMA / Humanoid Everyday 能跳过或简化重定向，而纯光学 MoCap 必须先过物理一致化层。整条链的端到端决策树见 [人形训练数据管线选型指南](../queries/humanoid-training-data-pipeline.md)。

## 常见误区

- **把 HiPHI 发布量当原始采集量**：617.5 h 包含镜像增强；Viewer Apache-2.0 也不覆盖 HF 数据的独立研究许可。

- **把 Humanoid Everyday 当 MoCap 重定向源**：它是 **机器人执行数据**，不解决「人体→机器人参考」问题。
- **忽视 PHUMA 与 AMASS 的重叠与差异**：PHUMA 策展自大规模互联网/Motion-X 系源，强调 **物理可信 + 已重定向**；AMASS 覆盖更广但 **伪影与重定向成本** 由用户承担。
- **LaFAN1 许可当 MIT**：**NC-ND** 限制衍生数据与商业再分发；OmniRetarget 因此 **不公开发布 LAFAN1 重定向结果**。
- **把 GRAIL 当真机 MoCap**：其为 **全合成 G1 轨迹**；视觉下游仍可能有 sim-to-real 鸿沟，且物体 USD 许可随 RoboCasa/ComAsset 等上游而异。
- **把 [Exercises Dataset](../entities/exercises-dataset.md) 当人形参考运动**：其为健身 **动作目录 + 180×180 GIF/缩略图 + 多语说明**（无 BVH/SMPL/关节序列）；适合 App/分类原型，**不能**直接做 WBT / AMP / 重定向输入。

## 工程实践

- **评测口径**：PHUMA 论文指出 0.5 m 成功率阈值下各数据集差距很小，0.15 m 才拉开；跨论文比较数据集时先对齐阈值与重定向方式。
- **混合来源**：PHUMA 在 MoCap 基底上加入全部视频来源时表现最佳（附录 E.1），可作为“MoCap + 过滤后视频”混合的参考；其中视频子集规模约为 MoCap 子集两倍，作者将差异归因于规模与多样性。
- **上实机前先看仿真跌倒率**：原文中 Humanoid-X 策略仿真跌倒率约为 AMASS 的 3 倍，因此实机只对比了 AMASS。
- **离线成本**：PhySINK 约 0.92 FPS（RTX 3090），属一次性离线开销。

## 局限

- 本页对照只覆盖**参考运动与操作数据**的选型，不替代各数据集自身的质量审计；除 PHUMA 外，其余数据集的指标依赖各实体页，未逐一重新核对原文。
- PHUMA 自身的边界（原文 §5）：仅平地 locomotion，不含场景交互与不平地形；大量视频运动在策展中被丢弃；实机对比只有 AMASS；PhySINK 不能完全消除伪影。因此遇到粗糙地形或物体交互需求，应转向 EgoHTR / OMOMO / HiPHI 等扩展项。

## 相关数据资源

- [ITW-Ego Plus](../entities/itw-ego-plus.md)：真实环境第一视角与全身运动；获取方式和许可待核验。

## 参考来源

- [HiPHI 论文摘录](../../sources/papers/hiphi_arxiv_2608_16222.md)
- [HiPHI 项目与数据开放核查](../../sources/sites/hiphi.md)

- [AMASS 站点归档](../../sources/sites/amass-dataset.md)
- [LaFAN1 仓库归档](../../sources/repos/ubisoft-laforge-animation-dataset.md)
- [OMOMO 仓库归档](../../sources/repos/omomo_release.md)
- [PHUMA 仓库归档](../../sources/repos/phuma.md)
- [Humanoid Everyday 项目页归档](../../sources/sites/humanoideveryday.md)
- [GRAIL 数据集 Hugging Face 归档](../../sources/sites/grail-locomanipulation-huggingface.md)
- [KungFuAthleteBot 论文来源笔记](../../sources/papers/kung_fu_athlete_bot.md)
- [EgoHTR 论文来源笔记](../../sources/papers/egohtr_arxiv_2607_13472.md)
- [EgoHTR 数据集 HF 归档](../../sources/sites/egohtr-dataset-huggingface.md)
- [Exercises Dataset 仓库归档](../../sources/repos/exercises-dataset.md) — 健身动作目录（非 MoCap）对照
- [HumanTracker 论文摘录](../../sources/papers/humantracker_arxiv_2608_13555.md) — 153 h 四族评测集（数据待发布）

## 关联页面

- [Motion Retargeting](../concepts/motion-retargeting.md)
- [Motion Data Quality（动作数据质量维度）](../concepts/motion-data-quality.md) — 把本表五集落到物理可行性/接触一致性/形态差距/规模多样性四个评估轴
- [人形训练数据管线选型指南](../queries/humanoid-training-data-pipeline.md) — 把本表作为「参考来源」第一层接入端到端三层决策树
- [Whole-Body Tracking Pipeline](../concepts/whole-body-tracking-pipeline.md)
- [OmniRetarget 数据集](../entities/omniretarget-dataset.md)
- [GRAIL Loco-Manipulation Dataset](../entities/grail-locomanipulation-dataset.md)
- [KungFuAthleteBot](../entities/paper-kungfuathlete-humanoid-martial-arts-tracking.md) — 武术高动态 + tracking∪recovery
- [EgoHTR](../entities/paper-egohtr.md) — rough-terrain 人–场景 4D；HF 数据已发布，代码待发布
- [KungfuBot / PBHC](../entities/paper-notebook-kungfubot-physics-based-humanoid-whole-body-cont.md) — LAFAN/AMASS/视频 → SMPL 训练输入（[repo](../../sources/repos/pbhc.md)）
- [Unitree G1](../entities/unitree-g1.md)
- [Exercises Dataset](../entities/exercises-dataset.md) — 健身目录/GIF；勿与本表 MoCap 源混用
- [HumanTracker](../entities/paper-humantracker.md) — 四族光学评测集 + HumanScore；数据待发布

## 推荐继续阅读

- [BFM 41 篇技术地图 § 数据集](../overview/bfm-41-papers-technology-map.md)
- [LIMMT（GQS 数据策展）](../methods/limmt-gqs-motion-curation.md) — AMASS / PHUMA 子集 plug-and-play 实验
