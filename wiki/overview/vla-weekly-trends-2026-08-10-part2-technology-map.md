---
type: overview
tags: [overview, survey, vla, technology-map, duomo-space]
status: complete
updated: 2026-12-10
related:
  - ../entities/paper-galaxea-g05.md
  - ../entities/paper-stellavla-structured-icl-vla.md
  - ../entities/paper-neural-introspection-gating.md
  - ../entities/paper-rlinf-vla.md
  - ../entities/paper-xcot-vla-driving.md
  - ../entities/paper-salt-vla-action-language-alignment.md
  - ../entities/paper-tmrl-diffusion-timestep-pretraining.md
  - ../entities/paper-midas-minimal-data-vla-adaptation.md
  - ../entities/paper-robo-harness-memory-ic-adaptation.md
  - ../entities/paper-vga-vision-geometry-action.md
  - ../entities/paper-embodied-multimodal-grounding-3dgs-mobile-manipulation.md
  - ../entities/paper-tcam-deformable-manipulation-wbcd.md
  - ../entities/paper-handprior-score-humanoid-dual-arm.md
  - ../entities/paper-drivevla-m0-failure-aware-memory.md
  - ../entities/paper-dura-diffusion-vla-visual-attack.md
  - ../overview/vla-weekly-trends-2026-08-10-part1-technology-map.md
  - ../overview/vla-weekly-trends-2026-08-10-part3-technology-map.md
  - ../overview/vla-weekly-trends-2026-08-10-part4-technology-map.md
  - ../methods/vla.md
sources:
  - ../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part2.md
summary: "多模空间 2026-10-01 策展：2026.08.10–08.16 一周 VLA 第二篇 15 论文——RL 平台、几何/3DGS 空间、记忆 harness 与 VLA 安全。"
---

# 一周 VLA 研究趋势（2026.08.10–08.16 · 第二篇）

> **本页定位**：为 [多模空间公众号第二篇盘点](https://mp.weixin.qq.com/s/OWV8elPNXIds3MCR5CU5VQ) 提供横切面索引；**15/15 各有独立 canonical 详情节点**（12× 新建 `paper-*` + 3× 复用），本页不替代单篇深读。

## 一句话观点

**第二篇主线：VLA 从统一训练/推理栈（RLinf、G0.5）、几何与 3D  grounding，走向模型外记忆 harness 与智驾/操控安全。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| RL | Reinforcement Learning | 强化学习 |
| 3DGS | 3D Gaussian Splatting | 三维高斯溅射场景表示 |

## 结构与流程图

以下按本页已归纳的机制与资料绘制，表示模块或阅读路径关系。

```mermaid
flowchart TD
    N0["本期 15 篇 VLA"]
    N1["架构与对齐"]
    N2["训练与效率"]
    N3["记忆与空间"]
    N4["智驾与安全"]
    N5["独立详情页"]
    N6["按目标深入"]
    N0 --> N1
    N0 --> N2
    N0 --> N3
    N0 --> N4
    N1 --> N5
    N2 --> N5
    N3 --> N5
    N4 --> N5
    N5 --> N6
```

## 节点索引（15/15）

### 架构 · 平台 · 对齐

- [RLinf-VLA](../entities/paper-rlinf-vla.md) — arXiv:2510.06710（v3 全文已核对：ManiSkill/LIBERO/RoboTwin 与吞吐加速边界见详情页）
- [G0.5](../entities/paper-galaxea-g05.md) — arXiv:2608.11739（复用）
- [StellaVLA](../entities/paper-stellavla-structured-icl-vla.md) — arXiv:2608.11671（复用）
- [XCoT-VLA](../entities/paper-xcot-vla-driving.md) — arXiv:2608.10976
- [SALT](../entities/paper-salt-vla-action-language-alignment.md) — arXiv:2608.10484

### 训练 · 效率

- [TMRL](../entities/paper-tmrl-diffusion-timestep-pretraining.md) — arXiv:2605.12236
- [MiDAS](../entities/paper-midas-minimal-data-vla-adaptation.md) — arXiv:2608.11363
- [Neural Introspection Gating](../entities/paper-neural-introspection-gating.md) — arXiv:2608.10824（复用）

### 记忆 · 空间 · 操控

- [RoboHarness（SJTU）](../entities/paper-robo-harness-memory-ic-adaptation.md) — arXiv:2603.24060（≠ [2607.18060 RoboHarness](../entities/paper-robo-harness.md)）
- [VGA](../entities/paper-vga-vision-geometry-action.md) — arXiv:2604.12908
- [Embodied MM Grounding（3DGS）](../entities/paper-embodied-multimodal-grounding-3dgs-mobile-manipulation.md) — arXiv:2608.10756
- [TCAM](../entities/paper-tcam-deformable-manipulation-wbcd.md) — arXiv:2608.10718
- [HandPriorScore](../entities/paper-handprior-score-humanoid-dual-arm.md) — arXiv:2608.11769

### 智驾 · 安全

- [DriveVLA-M0](../entities/paper-drivevla-m0-failure-aware-memory.md) — arXiv:2608.10413
- [DURA](../entities/paper-dura-diffusion-vla-visual-attack.md) — arXiv:2608.10393

## 与同系列的关系

- [第一篇](./vla-weekly-trends-2026-08-10-part1-technology-map.md)、[第三篇](./vla-weekly-trends-2026-08-10-part3-technology-map.md)、[第四篇](./vla-weekly-trends-2026-08-10-part4-technology-map.md) 与本篇 **arXiv 集合不重叠**（除复用的 G0.5 / StellaVLA / Neural Introspection 已在其他 ingest 出现）。

## 参考来源

- [wechat_duomo_vla_weekly_trends_2026-08-10_part2.md](../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part2.md)
