---
title: 人形训练数据管线选型指南
type: query
status: complete
created: 2026-06-19
updated: 2026-12-12
summary: 从原始动作捕捉 / 人体视频 → 重定向 → RL/IL 训练输入的端到端选型决策树，覆盖参考运动来源、重定向方案、训练范式三层取舍与典型失败模式。
tags: [dataset, motion-retargeting, data-pipeline, humanoid, training-data]
original:
  - ../../sources/papers/phuma_reading_arxiv_2510_26236_dpl.md
sources:
  - ../../sources/sites/hiw-500-dataset.md
  - ../../sources/sites/amass-dataset.md
  - ../../sources/repos/phuma.md
  - ../../sources/repos/omomo_release.md
  - ../../sources/sites/humanoideveryday.md
  - ../../sources/sites/rekadaily-10k.md
  - ../../sources/sites/humanplus-1000.md
  - ../../sources/papers/luna_arxiv_2606_31981.md
  - ../../sources/papers/ahoy_arxiv_2603_17975.md
---

> **Query 产物**：本页由以下问题触发：「我要训练一个人形全身策略，从**原始动作捕捉 / 人体视频**到能喂进 **RL/IL** 的训练输入，参考运动来源、重定向方案、训练范式三层各该怎么选？」
> 综合来源：[人形参考运动与操作数据集选型](../comparisons/humanoid-reference-motion-datasets.md)、[Motion Data Quality](../concepts/motion-data-quality.md)、[Motion Retargeting](../concepts/motion-retargeting.md)

# 人形训练数据管线选型指南

## TL;DR

| 层 | 关键问题 | 推荐入口 |
|----|----------|----------|
| ① 参考来源 | 要最大分布 / 物理可信 / 真机操作？ | [数据集五集选型](../comparisons/humanoid-reference-motion-datasets.md) |
| ② 重定向 | 形态差距多大、要不要物理一致化？ | [Motion Retargeting](../concepts/motion-retargeting.md) |
| ③ 训练范式 | 有奖励可定义吗、参考可执行吗？ | [RL vs IL](../comparisons/rl-vs-il.md) |
| 贯穿 | 数据能不能直接用？ | [Motion Data Quality](../concepts/motion-data-quality.md) 四轴体检 |

---

## 三层决策树

```mermaid
flowchart TD
  start[我有什么原始来源?]
  start -->|光学/惯性 MoCap| q1{形态差距大?<br/>人→机器人}
  start -->|人体视频| vid[先 3D 重建<br/>GVHMR/SAM3DBody → SMPL]
  start -->|真机执行数据| he[Humanoid Everyday 类<br/>跳过重定向]
  vid --> q1
  q1 -->|是 · 默认| rt[重定向层]
  q1 -->|否 · 同型机体| skip[可跳过重定向]
  rt --> q2{接触/物理可行?}
  q2 -->|否| phys[物理一致化<br/>PhySINK / ReActor / RL fine-tune]
  q2 -->|是| ref[物理可行参考轨迹]
  phys --> ref
  skip --> ref
  he --> q3
  ref --> q3{奖励可定义?}
  q3 -->|是 · 跟踪误差| rl[RL/WBT 训练]
  q3 -->|否 · 只有演示| il[IL/BC 训练]
```

---

## 第 1 层：参考运动来源

按目标任务在三类来源里选，先用 [Motion Data Quality](../concepts/motion-data-quality.md) 四轴粗筛：

| 来源类型 | 代表 | 优势 | 主要短板（质量轴） |
|----------|------|------|--------------------|
| 大规模人体 MoCap | [AMASS](../entities/amass.md) | 规模/多样性最强 | 物理可行性弱、形态差距大 |
| 高质量棚拍 MoCap | [LaFAN1](../entities/lafan1-dataset.md) | 干净、含 recovery | 规模小、**NC-ND 许可** |
| 人–物交互 MoCap | [OMOMO](../entities/omomo-dataset.md) | HOI / loco-manip 源 | 接触需对齐、规模中等 |
| 已重定向 locomotion | [PHUMA](../entities/dataset-bfm-phuma.md) | **物理可信 + 免重定向** | 分布由策展决定 |
| 真机操作数据 | [Humanoid Everyday](../entities/humanoid-everyday-dataset.md) | 天然物理可行、多模态 | 任务相对策展、非参考库 |
| 真机 in-the-wild 遥操作 | [HIW-500](../entities/hiw-500-dataset.md) | **500+ h** 家庭场景、语言子任务标注、开源规模大 | 夹爪末端、地域/户型偏差、LeRobot 格式待全量 |
| 野外人类中心操作（人手） | [WIYH](../entities/paper-wiyh.md) | **~1045 h** · 3D 手/腕+触觉+深度/掩码/VLM 标注；Oracle Suite 采集；跨本体 VLA 预训练实证 | **非机器人轨迹**；CC BY-NC-SA；全量 ~36 TB；需重定向或 co-training |
| 纯仿真 teleop + 视觉扩增 | [OASIS](../entities/paper-loco-manip-04-oasis.md) | Real-to-Sim 资产、VR 仿真 teleop、离线域随机化渲染；**纯仿真数据可 ≥ 等量真机 teleop** | 资产/接触精度依赖生成模型；motion 多样性受操作员上限 |
| 人体视频 | [GVHMR](../entities/gvhmr.md) / [VideoMimic](../entities/videomimic.md) | 规模可极大 | 3D/接触信息弱，需重建 |
| 家务 egocentric 人视频（开放） | [RekaDaily-10k](../entities/rekadaily-10k-dataset.md) | **10k+ h** 目标、Apache 2.0 ungated、家庭无剧本；可作视觉/语言先验 | **无** 原生手姿/关节；进策略需重建或仅作预训练层 |
| 同步 ego + 度量全身/手/SLAM | [HumanPlus-1000](../entities/humanplus-1000-dataset.md) | **1000+ h** 目标；HDF5 内 SMPL-H/MANO/SLAM/IMU/深度对齐；MIT viewer | 预览 100 session；**CC BY-NC**；全量申请；仍非机器人 DOF |
| 面部视频（telepresence/表情） | [Face Anything](../entities/paper-face-anything-4d-face-reconstruction.md) | 前馈 **4D 面部几何+跟踪** | 与全身 SMPL 链路分离；野外泛化待验证 |
| 标定多视角面部注册 | [SHELLS](../entities/paper-shells-layered-surface-sampling.md) | 固定拓扑 ~18k 顶点、亚秒级前馈；纯合成训练可泛化棚拍 | **未开源**；需标定多视角；非细皱纹/发须外包络 |
| 完整人头神经 morphable model | [NPHM](../entities/paper-nphm.md) | CVPR 2023：5200+ 扫描训练；SDF+形变+局部场；**GitHub+预训练** 可拟合 | 全量扫描 **申请表**；默认 **点云拟合** 非单目 RGB（见 MonoNPHM） |
| 多视角着装数字人（telepresence） | [UMA](../entities/paper-uma.md) | 40×6K 长序列 + 可驱动超精细几何/外观；推理与 demo 已开源 | 人物特异单层模板；训练工具待发；非机器人策略数据 |
| 隐式 2D 驱动 3DGS 动画 | [LUNA](../entities/paper-luna-universal-3d-human-animation.md) | RGB / 关键点 / 草图 → 规范高斯形变，推理不走 LBS | **截至 2026-09-05 未开源**；输出是 splat **不是**关节；核心数据专有 |
| 遮挡 YouTube → 可动画 3DGS | [AHOY](../entities/paper-ahoy.md) | 单目重度遮挡视频 + 扩散幻觉监督 → 完整 pose-dependent avatar | **截至 2026-09-06 未开源**；多阶段优化慢于前馈；幻觉未见区域有风险 |

**决策要点**：目标是 G1/H1-2 全身跟踪且不想从零重定向 → 直接选 PHUMA；要最大人体分布 → AMASS；要物体交互 → OMOMO；要真机操作模仿 → Humanoid Everyday；要 **家庭 in-the-wild 长程家务遥操作** 且需最大开源规模 → HIW-500；要 **野外人类手操作 + 3D/触觉/VLM 对齐** 作 VLA 预训练或杂乱场景 co-training → [WIYH](../entities/paper-wiyh.md)；要 **绕开真机 teleop 复位/空间成本** 且接受仿真资产管线 → OASIS；要 **公开可商用的家庭 ego 视觉/语言先验**（非机器人轨迹）→ RekaDaily-10k。

---

## 第 2 层：重定向方案

形态差距是否可忽略，决定是否进入本层（详见 [Motion Data Quality §3](../concepts/motion-data-quality.md)）。需要时按「先几何、后动力学」分层：

| 子层 | 作用 | 代表方法 |
|------|------|----------|
| 运动学映射 | 解骨架/角度/关键点对应 | [GMR](../methods/motion-retargeting-gmr.md) |
| 物理一致化 | 补质心/力矩/接触可行性 | [ReActor](../methods/reactor-physics-aware-motion-retargeting.md)、QP（HALO）、RL fine-tune |

**典型失败模式**：只做几何映射就上机 → 脚滑、自碰、穿地；目标函数权重见 [重定向目标函数形式化](../formalizations/motion-retargeting-objective.md)。方法谱系选型见 [GMR vs NMR vs ReActor](../comparisons/gmr-vs-nmr-vs-reactor.md)。

> 已重定向数据集（PHUMA）已内含运动学+物理两层，可直接进第 3 层。

---

## 第 3 层：训练范式

把重定向产物 / 真机演示当训练输入，按「奖励能否定义」分流：

| 范式 | 适用 | 入口 |
|------|------|------|
| RL / WBT | 参考可执行、误差可作奖励 | [Whole-Body Tracking Pipeline](../concepts/whole-body-tracking-pipeline.md) |
| AMP 风格先验 | 要保留运动风格 | [Motion Retargeting §与 AMP/ASE 关系](../concepts/motion-retargeting.md) |
| IL / BC | 只有演示、奖励难定义 | [Imitation Learning](../methods/imitation-learning.md) |

换机体时进入迁移阶段，见 [跨具身策略迁移选型指南](./cross-embodiment-transfer-strategy.md)。若只是同形态升级相机/夹爪并复用旧 teleop，先按 [Emergent Transfer](../entities/paper-emergent-transfer-cross-config.md) 把新机推过迁移阈值再混 legacy。

---

## 推荐 pipeline（端到端）

```text
原始来源（MoCap / 视频 / 真机）
  → [视频] 3D 重建 → SMPL
  → Motion Data Quality 四轴体检
  → [形态差距大] 重定向（GMR）→ 物理一致化（PhySINK/ReActor）
  → 物理可行参考 / 真机演示
  → [可定义奖励] RL/WBT  ·  [仅演示] IL/BC
  → Sim2Real 收尾
```

---

## 常见误区

1. **跳过四轴体检直接训**：物理不可行的参考会让 RL 学到不存在的力矩需求。
2. **把人体视频规模当万能**：视频 3D/接触信息弱，不补重建则接触一致性塌缩。
3. **几何重定向 = 可上机**：缺动力学一致化层，脚滑/自碰会进入策略。
4. **PHUMA 当 AMASS 用**：PHUMA 已重定向且策展，分布更窄但免工程；AMASS 覆盖广但成本自担。
5. **Humanoid Everyday 当重定向源**：它是机器人执行数据，不解决「人→机器人参考」问题。
6. **「仿真数据一定不如真机」**： [OASIS](../entities/paper-loco-manip-04-oasis.md) 在 G1 loco-manip 上报告 **等量纯仿真 teleop 可匹配或超过真机 teleop**，但依赖视觉域随机化与资产质量；混合数据往往最优。

---

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MoCap | Motion Capture | 动作捕捉，参考运动主要来源 |
| RL | Reinforcement Learning | 通过环境交互最大化回报学习策略 |
| IL | Imitation Learning | 从演示学习，奖励难定义时主路线 |
| BC | Behavior Cloning | 状态→动作监督式模仿，易受分布偏移 |
| WBT | Whole-Body Tracking | 全身跟踪 RL 任务 |
| SMPL | Skinned Multi-Person Linear Model | 人体参数化模型与重定向源 |
| AMP | Adversarial Motion Prior | 从 MoCap 提取运动风格先验约束 RL |
| HOI | Human-Object Interaction | 人–物交互任务域 |
| Sim2Real | Simulation to Real | 仿真策略迁移落地真机 |

## 参考来源

- [AMASS 站点归档](../../sources/sites/amass-dataset.md)
- [PHUMA 仓库归档](../../sources/repos/phuma.md)
- [OMOMO 仓库归档](../../sources/repos/omomo_release.md)
- [Humanoid Everyday 项目页归档](../../sources/sites/humanoideveryday.md)
- [HIW-500 项目页归档](../../sources/sites/hiw-500-dataset.md)
- [oasis_humanoid_loco_manip_2606_08548.md](../../sources/papers/oasis_humanoid_loco_manip_2606_08548.md) — OASIS 纯仿真 loco-manip 数据采集（arXiv:2606.08548）
- [LUNA 论文摘录](../../sources/papers/luna_arxiv_2606_31981.md) — 隐式 2D 驱动 3DGS；外观层，不是第 2 层关节输入
- [AHOY 论文摘录](../../sources/papers/ahoy_arxiv_2603_17975.md) — 遮挡 YouTube 视频重建可动画 3DGS；外观层，非重定向输入

## 关联页面

- [人形参考运动与操作数据集选型](../comparisons/humanoid-reference-motion-datasets.md) — 第 1 层来源选型主表
- [Motion Data Quality](../concepts/motion-data-quality.md) — 贯穿全链的四轴质量体检
- [Motion Retargeting](../concepts/motion-retargeting.md) — 第 2 层映射与物理一致化总览
- [Motion Retargeting Pipeline](../concepts/motion-retargeting-pipeline.md) — 重定向端到端工程链路
- [GMR vs NMR vs ReActor](../comparisons/gmr-vs-nmr-vs-reactor.md) — 重定向方法谱系选型
- [Whole-Body Tracking Pipeline](../concepts/whole-body-tracking-pipeline.md) — 第 3 层 RL/WBT 训练消费侧
- [Imitation Learning](../methods/imitation-learning.md) — 仅有演示时的训练范式
- [跨具身策略迁移选型指南](./cross-embodiment-transfer-strategy.md) — 换机体后的迁移决策
- [Emergent Transfer](../entities/paper-emergent-transfer-cross-config.md) — 同形态跨配置时遗留示教的三相复用规则
- [RL vs IL](../comparisons/rl-vs-il.md) — 第 3 层范式分流的总论
- [OASIS（论文实体）](../entities/paper-loco-manip-04-oasis.md) — 纯仿真 VR teleop + 视觉域随机化 loco-manip 数据管线
- [Loco-Manipulation](../tasks/loco-manipulation.md) — loco-manip 任务定义与数据路线谱系
- [LUNA](../entities/paper-luna-universal-3d-human-animation.md) — 数字人外观动画层；不能当第 2 层重定向输入
- [AHOY](../entities/paper-ahoy.md) — 遮挡野外视频 → 3DGS 数字人；同属外观层对照
- [KIWI](../entities/paper-kiwi-kinematic-interface-wild.md) — 360° 相机（含内置 IMU 离线定位）双臂采数：一次录制导出双手 6-DoF、夹爪开度与 3DGS 场景

## 一句话记忆

> **来源（要分布还是物理可信）→ 重定向（形态差距决定要不要、要几层）→ 范式（奖励可定义就 RL 否则 IL），四轴体检贯穿三层。**
