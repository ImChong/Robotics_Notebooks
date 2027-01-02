---
type: entity
tags:
  - paper
  - world-action-models
  - tactile
  - contact-rich
  - flow-matching
  - manipulation
status: complete
updated: 2027-01-02
arxiv: "2607.02503"
related:
  - ../overview/wm-action-consequence-category-02-contact-modeling.md
  - ../overview/world-model-physics-fidelity-outputs.md
  - ../concepts/world-action-models.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../overview/robot-world-models-action-consequence-technology-map.md
  - ../entities/paper-taco-tactile-wm-vla-posttrain.md
  - ../entities/paper-current-as-touch-proprioceptive-contact.md
  - ../entities/paper-n0-twam.md
  - ../entities/paper-vitacworld.md
  - ../entities/paper-physcore.md
  - ../entities/neoteai.md
  - ./paper-fact-egoforce-human-dexterity.md
original:
  - ../../sources/papers/vt_wam_arxiv_2607_02503.md
sources:
  - ../../sources/papers/vt_wam_arxiv_2607_02503.md
  - ../../sources/blogs/wechat_embodied_ai_lab_robot_world_models_action_consequence_2026.md
  - ../../sources/blogs/wechat_embodied_ai_lab_world_model_physics_fidelity.md
summary: "VT-WAM（arXiv:2607.02503）：统一流匹配联合预测未来视觉、触觉形变与动作；非对称 MoT + 接触门控 AVTAG；六类真机接触任务平均 71.67%（+26.67pp vs Fast-WAM、+35.84pp vs OmniVTLA）。"
authors:
  - "Shuai Tian"
  - "Yupeng Zheng"
  - "Yuhang Zheng"
  - "Songen Gu"
  - "Yujie Zang"
  - "Yuxing Qin"
  - "Weize Li"
  - "Haoran Li"
  - "Wenchao Ding"
  - "Dongbin Zhao"
institutions: [casia, ucas, nus, fudan, tars-robotics]
---

# VT-WAM（Visual-Tactile World Action Model · arXiv:2607.02503）

**VT-WAM**（*VT-WAM: Visual-Tactile World Action Model for Contact-Rich Manipulation*，[arXiv:2607.02503](https://arxiv.org/abs/2607.02503)，中科院自动化所 / TARS Robotics 等，[vt-wam.github.io](https://vt-wam.github.io/)）在 **统一流匹配框架** 内 **联合学习未来视觉、触觉形变与动作**；通过 **非对称 MoT 注意力** 用首帧视觉锚定场景、完整触觉序列建模接触演化，并以 **接触门控 AVTAG** 在接触阶段提高动作对触觉证据的依赖。

> 署名核对（2027-01-02）：[arXiv:2607.02503v1 原文首页](https://arxiv.org/html/2607.02503v1)（[作者元数据](https://arxiv.org/abs/2607.02503v1)）。署名机构：Institute of Automation, Chinese Academy of Sciences；University of Chinese Academy of Sciences；National University of Singapore；Fudan University；TARS Robotics。按论文署名保留机构名称；不把资助、机器人平台或独立研究者作机构。

## 一句话定义

**不只把触觉当静态附加输入——预测形变如何随动作演化，并在接触窗口强制动作查询「看」触觉。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 视觉-触觉-动作 **联合** 生成策略 |
| MoT | Mixture-of-Transformers | 三模态专家 + 非对称跨注意力 |
| AVTAG | Action-Visual-Tactile Attention Guidance | 接触阶段 **训练期** hinge ranking 损失 |
| CFM | Conditional Flow Matching | 视觉/触觉/动作三头 velocity field 目标 |
| VAE | Variational Autoencoder | Wan2.2 视频 VAE + 预训练触觉 VAE |
| F/T | Force/Torque | 触觉形变为 **3D deformation field**（双触觉面） |
| Fast-WAM | — | 纯视觉 WAM 基线（**45.00%** 平均） |

## 为什么重要

- **接触丰富任务的「时序稀疏性」：** 触觉只在 **短接触窗口** 高信息；视觉帧帧稠密 → 联合训练易 **视觉主导**；VT-WAM 用 **触觉形变预测 + AVTAG** 把因果关键信号 **绑进动作生成**。
- **相对纯视觉 WAM 的大幅增益：** 六任务平均 **71.67%**，较 [Fast-WAM](../methods/generative-world-models.md) **+26.67pp**、较 OmniVTLA **+35.84pp**——说明 **建模触觉动力学** 而非仅 conditioning。
- **与 [TACO](./paper-taco-tactile-wm-vla-posttrain.md)、[Current as Touch](./paper-current-as-touch-proprioceptive-contact.md) 构成接触三角**：VT-WAM **闭环策略**；TACO **失败→纠错数据**；Current as Touch **本体电流替代外置触觉**。
- **Visual-cache 推理模式：** 非对称注意力允许 **首帧视觉锚 + 全触觉序列**，部署时可 **缓存视觉** 而不丢接触动力学（见论文 inference 设定）。

## 核心原理与方法

| 模块 | 方法要点 |
|------|----------|
| **视觉专家** | 腕部相机 $\mathbf{O}^v$ → Wan2.2 VAE → visual tokens；预测 **未来视觉** velocity field |
| **触觉专家** | 双表面 3D 形变 $\mathbf{O}^t$ → 触觉 VAE tokens；预测 **触觉形变演化** |
| **动作专家** | action chunk 线性投影 → action tokens；输出 **可执行 chunk** |
| **非对称 MoT Attention** | Q/K/V 按 visual–tactile–action 拼接；**掩码 $\mathbf{M}$** 控制：动作可读 **首帧视觉锚** + **全触觉序列** |
| **AVTAG（训练期）** | 接触阶段 hinge ranking：**动作 query 对触觉 key 的注意力应高于视觉**；推理 **不改架构** |
| **联合 CFM 目标** | 三模态 velocity field 同框架匹配；语言 + 本体经 cross-attention 注入各专家 |

### 视觉-触觉-动作联合流匹配

```mermaid
flowchart TB
  subgraph obs [观测]
    OV[腕部视频 O^v]
    OT[触觉形变 O^t]
    S[本体 + 语言]
  end
  subgraph experts [三专家 MoT]
    VE[视觉专家\nWan2.2 VAE]
    TE[触觉专家\nTactile VAE]
    AE[动作专家]
  end
  MOT[非对称 MoT Attention\n首帧视觉锚 + 全触觉时序]
  AVTAG[AVTAG 接触门控\n仅训练期]
  OUT[未来视觉 + 触觉形变 + 动作 chunk]
  OV --> VE
  OT --> TE
  S --> VE & TE & AE
  VE --> MOT
  TE --> MOT
  AE --> MOT
  MOT --> OUT
  MOT -.->|仅训练的注意力损失| AVTAG
```

### 六类真机任务（表 I）

| 任务 | Fast-WAM | OmniVTLA | VT-WAM |
|---|---:|---:|---:|
| 擦白板 | 70% | 45% | 90% |
| 擦花瓶 | 55% | 30% | 85% |
| 削黄瓜 | 45% | 25% | 70% |
| 插插头 | 20% | 40% | 60% |
| 刷卡 | 55% | 35% | 70% |
| 插管 | 25% | 40% | 55% |
| 六任务平均（含表面任务部分信用） | 45.00% | 35.83% | 71.67% |

## 工程实践

- 硬件为 xArm7、Robotiq 2F-85、双 Xense 35×20 的 3D 形变场及 128×128 腕相机；全模态同步重采样到 30 Hz，不能把形变场直接等同于标定后的六维力/力矩。
- 每任务 100 条示范、各方法分别单任务训练、每任务 20 次评测。表面任务以 0/0.5/1 给部分信用，插入任务为二值；71.67% 是这套混合评分口径的均值。
- 真机 visual-cache 模式去掉未来视觉，但仍联合去噪未来触觉和动作（A100、10 步）；只有 AVTAG 辅助 loss 在推理完全移除。多任务训练尚未验证。

## 源码运行时序图

**不适用**：2026-11-13 官方项目页 Code 为 Coming Soon，链接仍是占位 `#`，未找到可运行官方入口。

## 实验要点

| 轴 | 报告口径（以论文为准） |
|----|------------------------|
| **六真机接触任务平均 SR** | **71.67%** |
| **vs Fast-WAM** | **+26.67pp** |
| **vs OmniVTLA** | **+35.84pp** |
| **消融** | 去触觉动力学建模 / 去 AVTAG 均 **显著降点** |
| **硬件** | 腕部相机 + 双触觉形变传感（见项目页） |
| **项目** | [vt-wam.github.io](https://vt-wam.github.io/) |

## 结论

**VT-WAM 的主张不是「再加一路触觉输入」，而是把触觉形变当成必须被预测的动力学量，并用注意力门控强行把接触窗口的因果信号绑进动作生成。**

- 真正起作用的是两件事叠加：**预测触觉形变演化** 与 **AVTAG 接触门控**；消融显示去掉任一都显著降点，六任务平均 **71.67%**（较 Fast-WAM **+26.67pp**、较 OmniVTLA **+35.84pp**）。
- 代价被压在训练侧：AVTAG 是训练期 hinge ranking 辅助损失，推理零额外模块；非对称 MoT 的「首帧视觉锚 + 全触觉序列」还让部署可缓存视觉而不丢接触动力学。
- 适用边界很窄：依赖 **高分辨率双面 3D 形变传感** 这一特定硬件与表示；长程任务的误差累积未充分验证，跨物体泛化仍受数据规模约束。
- 与 [TACO](./paper-taco-tactile-wm-vla-posttrain.md)（VLA 后训练纠错）、[Current as Touch](./paper-current-as-touch-proprioceptive-contact.md)（本体电流替代外置触觉）对照：本页是 **原生联合出动作** 的闭环策略；与 [ViTacWorld](./paper-vitacworld.md) 对照：后者把视触觉 WM 当 dream 数据生成器/评估器，不直出动作。

## 与其他工作对比

| 工作 | 关系 |
|------|------|
| **[TACO](./paper-taco-tactile-wm-vla-posttrain.md)** | **VLA 后训练纠错**；VT-WAM **原生 WAM 联合预测** |
| **[Current as Touch](./paper-current-as-touch-proprioceptive-contact.md)** | **无外置触觉** 路线；VT-WAM 假设 **高分辨率形变传感** |
| **Fast-WAM / Motus / LingBot-VA** | 纯 **视觉 WAM**；缺触觉形变分支 |
| **VT-WM / OmniVTA** | 触觉 WM **用于规划或 reflex**；VT-WAM **耦进单一 CFM 动作头** |
| **OmniVTLA 等 tactile VLA** | 触觉作 **策略输入**；少 **预测形变动力学** |
| **[𝒩₀-TWAM](./paper-n0-twam.md)** | 同族视触觉 Joint WAM；**NeoData 规模化** + 预测/观测双通路 + 非对称 MoT；入库日模型仓仍占位 |

## 常见误区或局限

- **误区：** 认为加触觉通道即可；关键是 **预测形变演化 + 接触门控注意力**，否则视觉仍主导。
- **误区：** AVTAG 会改变推理图；实际为 **训练期辅助损失**，部署 **零额外模块**。
- **局限：** 依赖 **特定触觉硬件与形变表示**；长程任务 **误差累积** 未充分验证；跨物体泛化仍受数据规模约束。

## 关联页面

- [wm-action-consequence-category-02-contact-modeling](../overview/wm-action-consequence-category-02-contact-modeling.md) — 接触状态建模 hub
- [世界模型物理保真度输出轴](../overview/world-model-physics-fidelity-outputs.md) — 「触觉」输出族
- [动作后果技术地图](../overview/robot-world-models-action-consequence-technology-map.md) — 四类接触信号索引
- [World Action Models](../concepts/world-action-models.md) — Joint WAM 扩展至触觉
- [Deform360](./paper-deform360-deformable-visuotactile-dataset.md) — 视触觉数据层对照
- [𝒩₀-TWAM](./paper-n0-twam.md) — NeoteAI 触觉原生 WAM（规模化对照）
- [ViTacWorld](./paper-vitacworld.md) — 视触觉 WM 作 dream 数据生成器/评估器（非联合出动作）
- [PhysCoRe](./paper-physcore.md) — 可变形物理混合对照（MPM，非触觉）
- [VLA](../methods/vla.md) — OmniVTLA 等 tactile VLA 基线
- [FACT（EgoForce）](./paper-fact-egoforce-human-dexterity.md) — 同样预测接触后果，但预测的是未来指尖力，并以约 2,000 h 人类触觉示范预训练

## 推荐继续阅读

- [VT-WAM 论文（arXiv:2607.02503）](https://arxiv.org/abs/2607.02503)
- [VT-WAM 项目页](https://vt-wam.github.io/)
- [TACO 论文实体](./paper-taco-tactile-wm-vla-posttrain.md)
- [Current as Touch 论文实体](./paper-current-as-touch-proprioceptive-contact.md)

## 参考来源

- [VT-WAM: Visual-Tactile World Action Model for Contact-Rich Manipulation：全文通读归档](../../sources/papers/vt_wam_arxiv_2607_02503.md)

- [具身智能研究室 · 世界模型动作后果专题导读（2026-07）](../../sources/blogs/wechat_embodied_ai_lab_robot_world_models_action_consequence_2026.md)
- [具身智能研究室 · 世界模型物理保真度导读（2026-07-27）](../../sources/blogs/wechat_embodied_ai_lab_world_model_physics_fidelity.md)
- [VT-WAM 论文（arXiv:2607.02503）](https://arxiv.org/abs/2607.02503)
