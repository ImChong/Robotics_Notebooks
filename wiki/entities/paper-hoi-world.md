---
type: entity
project_id: hoi-world
arxiv: "2612.40471"
project: https://hoiworld4d.github.io/
tags: [paper, world-model, hoi, hand-object-interaction, 4d, diffusion, hkust, cuhk, sjtu, tsinghua]
status: complete
updated: 2026-12-29
summary: "HOI-World 将手物 canonicalized 4D 点云和视频 token 拼接联合扩散，再从几何对应恢复 MANO 与刚体物体位姿。"
original:
  - ../../sources/papers/hoiworld-arxiv-2612-40471.md
sources:
  - ../../sources/papers/hoiworld-arxiv-2612-40471.md
  - ../../sources/sites/hoi-world.md
related:
  - ../methods/macrodata-egocentric-hand-action.md
  - ../methods/uhas-unified-hand-action-space.md
  - ./dataset-hot3d.md
  - ./paper-sa-2603-13615-egohoi-egocentric-world-model-for-photorealistic.md
  - ../../roadmap/depth-contact-manipulation.md
---

# HOI-World：手物交互视频与 4D 几何联合生成

## 一句话定义

给定文本、首帧图像以及手物首帧3D几何，在同一个视频扩散过程预测未来视频与有实例/初始位置对应的完整点云，再拟合参数化手和刚体物体运动。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| HOI | Hand-Object Interaction | 手物交互 |
| VAE | Variational Autoencoder | 视频与点云潜空间编码 |
| DiT | Diffusion Transformer | 联合视频几何去噪 |
| MANO | Model with Articulated hand and shape | 参数化手部网格 |
| ICP | Iterative Closest Point | 物体刚体配准精化 |
| CSIoU | Contact-State Intersection over Union | 接触状态时序重合 |
| IV | Interpenetration Volume | 几何穿透体积 |

## 为什么重要

图像中遮挡会让先生成视频再独立恢复运动不稳定。联合显式几何与视觉先验可提供预测对应关系，但其几何仍非实测接触、动力学真值或机器人动作。

| 核心信息 | 内容 |
|---|---|
| 机构 | 香港科技大学、香港中文大学、上海交通大学、上海期智研究院、清华大学 |
| 版本 | arXiv v1，2026-12-24 |
| 模型 | CraftsMan3D 点云 VAE + Wan2.2-5B |
| 数据 | HOT3D、TACO，Qwen2-VL 文本标注 |
| 算力 | VAE16×A100 2天，DiT32×A100 14天 |
| 开放 | 论文与项目展示；无已确认源码/权重 |

## 核心原理

1. 每帧8192手物表面点，9通道＝当前 xyz + 首帧对应 xyz + 实例标记3维。首帧从标注 mesh 或 HaMeR、MoGe-2 及语言模型构造的物体模板估计。
2. 预训练点云 VAE 适配到每帧1024×64 tokens，解码占据、初始坐标与实例；64³ coarse grid 后每活动单元4³ refinement。训练置信来自标注而不是碰撞模拟。
3. Wan2.2 视频 VAE 时间压缩4；采样41帧，几何每4帧对齐，几何投影与视频 token 拼接，统一 flow-matching DiT。两个 VAE 与文本编码器冻结；首帧几何作为τ0干净锚点。推理50去噪步、CFG3.5。
4. 物体 canonical-current 对应求刚体姿态并 ICP 平滑；手部 canonical 点绑定到初始 MANO 三角形/重心权重，固定绑定可微查询，通过优化全局转3、关节45、平移3拟合。

## 流程总览

```mermaid
flowchart TD
  I["首帧 RGB + 文本"] --> D["联合 DiT"]
  G["首帧手物几何"] --> G0["点云 VAE 干净锚点"]
  G0 --> D
  V["视频 latent 与每四帧几何 latent"] --> D
  D --> O["视频 VAE 解码"]
  D --> P["点云占据及对应解码"]
  P --> R["canonical 对应刚体配准与 ICP"]
  P --> M["三角形固定重心 anchor 拟合 MANO"]
```

## 实验结果与基线对比

| TACO split | CSIoU 本方法 vs SyncDiff（%） | IV 本方法 vs SyncDiff（cm³） |
|---|---:|---:|
| Test1 已见 | 75.10 vs 73.00 | 4.92 vs 6.64 |
| Test2 未见形状 | 67.85 vs 70.94 | 3.73 vs 3.81 |
| Test3 未见组合 | 49.30 vs 43.22 | 4.56 vs 4.02 |
| Test4 未见类别 | 24.15 vs 26.70 | 4.88 vs 7.73 |

生成基线5/8列最好，不是全面最优。基线未拥有完全相同首帧条件。表2人工判定 NP/KP/SC/VGC 77.1/74.3/69.3/76.4%，VLM100例79/76/74/75%；正文与附录D的人工打分次数描述不一致，不能确定独立标注量。去 video 在 Test4 IoU 稍高0.7pp，完整模型其他消融表现较强。

## 结论

视频先验和带对应的点云联合生成有利于手物未来几何建模，但不是可直接驱动灵巧手的闭环 controller。

- 先检验首帧几何和实例识别的可靠度。
- 除看视频，还应检查对应、接触时序和穿透。
- 几何估计与 MANO 拟合只是人手轨迹；机器人需要重定向和独立执行验证。
- 附录评审口径不一致应保留，不把主观通过率当成物理真值。

## 工程实践

可分别核验生成深度、实例身份、时间对应与拟合后的姿态偏差。高频接触闭环必须单独建立。源码运行时序图不适用：截至2026-12-29作者项目未列公开实现/权重；未运行模型。

## 局限与风险

只处理刚体而非关节或柔性物体，首帧估计误差会传递；41帧范围、几何每4帧，50步生成未报告实时延迟。无物理约束仍有穿透，未验证策略训练和真机成功率，算力较高。

## 关联页面

- [第一人称手部动作](../methods/macrodata-egocentric-hand-action.md)
- [统一手动作空间 UHAS](../methods/uhas-unified-hand-action-space.md)：对照 MANO 几何与不同机器人手的重定向接口。
- [HOT3D](dataset-hot3d.md)
- [EgoHOI](paper-sa-2603-13615-egohoi-egocentric-world-model-for-photorealistic.md)
- [接触操作路线](../../roadmap/depth-contact-manipulation.md)

## 参考来源

- [全文与附录](../../sources/papers/hoiworld-arxiv-2612-40471.md)
- [作者项目](../../sources/sites/hoi-world.md)

## 推荐继续阅读

- [原文 PDF](https://arxiv.org/pdf/2612.40471v1)
