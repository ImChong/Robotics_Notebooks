---
type: entity
project_id: naviwam
arxiv: "2612.30565"
tags: [paper, world-action-models, navigation, vln, video-generation, galbot, pku, tsinghua, ruc]
status: complete
updated: 2026-12-28
summary: "用共享双流 MMDiT 分别调用轨迹预测（Policy）与 DINOv2 patch 网格下一帧预测（NF），无需动作标注即可借互联网/目标场景视频离线适配，RxR-CE 达 63.6%/52.5%。"
original: ../../sources/papers/naviwam-arxiv-2612-30565.md
sources:
  - ../../sources/papers/naviwam-arxiv-2612-30565.md
  - ../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md
related:
  - ../concepts/world-action-models.md
  - ../tasks/vision-language-navigation.md
  - ../methods/generative-world-models.md
  - ../overview/embodied-ai-year-end-39-projects-technology-map.md
---

# NaviWAM：面向具身导航的耦合世界–动作预测

[arXiv:2612.30565v1](https://arxiv.org/abs/2612.30565)

## 一句话定义

通过共享双流 MMDiT 分别调用局部轨迹预测（Policy）与空间分块下一帧 DINOv2 特征预测（NF），既能吸收无轨迹互联网视频与目标场地巡游录像，又能在部署期免生未来帧直出路径的具身导航 WAM。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| NF | Next-Frame Feature Prediction | 预测下一帧冻结 DINOv2 空间 patch 网格特征 |
| TDHS | Temporal–Diversity Hybrid Sampling | 融合时间近因与视觉多样性的历史帧采样策略 |
| MMDiT | Multimodal Diffusion Transformer | 视觉流与动作流联合注意力的共享双流扩散骨干 |
| SR / SPL | Success Rate / Success weighted by Path Length | 导航成功率与路径长度加权成功率 |
| nDTW | normalized Dynamic Time Warping | 衡量预测路线与参考轨迹形状一致性的指标 |

## 核心信息

| 项目 | 说明 |
|------|------|
| 论文标题 | NaviWAM: Coupled World–Action Prediction for Embodied Navigation |
| 机构 | 银河通用（Galbot）、北京大学（PKU）、清华大学（Tsinghua）、中国人民大学（RUC） |
| 版本 | arXiv:2612.30565v1（2026-12-18） |
| 模型 / 训练 | Qwen3-VL-4B（冻结视觉编码与词嵌入）+ 256.6M 双流 MMDiT；32×H100 约 1 天 |
| 开源状态 | 截至 2026-12-28 原文未列项目页或公开仓库 |

## 为什么重要

连续导航轨迹标注只能监督低维 `(Δx, Δy, Δθ)` 路点，既难以约束沿途丰富的空间视觉变化，也无法利用海量无轨迹的室内外巡游视频。到新场地时，人工采集带轨迹导航数据远贵于随手录一段视频。

## 核心原理

1. **TDHS 历史采样**：融合 NavFoM 式时间近因采样与「最大最小余弦距离」多样性帧选择，按时间序送入 Qwen3-VL-4B 获取条件隐状态 $\mathbf{H}_t$。
2. **共享双流 MMDiT 的双任务分离调用**：
   - **Policy 任务**：输入噪声局部轨迹 + 未来特征占位符 $\mathbf{P}^v$，仅监督轨迹流匹配速度。
   - **NF 任务**：输入噪声下一帧冻结 DINOv2 patch 网格 + 可学习动作查询 $\mathbf{P}^a$，仅监督特征速度。两任务共享预测骨干及跨流注意力与可训练 VLM 语言块，使无轨迹 NF 损失能反哺导航表征。
3. **两阶段训练与离线视频适配**：Stage I 混合 2.3M Habitat（R2R-CE/RxR-CE）轨迹与 1.38M 额外视频（RoomTour3D 0.3M + Sekai 0.3M + Isaac 0.78M，P:NF=1:1.6）；Stage II 保持源轨迹回放并混入目标场景无动作视频做 NF 适配（测试路线与适配路线不重叠）。推理仅采样 Policy。

## 流程总览

```mermaid
flowchart TD
  HIS["观测历史 + 指令 / 相对目标"] --> TDHS["TDHS 时间近因 + 视觉多样性采样"]
  TDHS --> VLM["Qwen3-VL-4B 隐状态 H_t（冻结视觉/词嵌入）"]
  VLM --> MM["共享 256.6M 双流 MMDiT"]
  VID["无轨迹视频 (RoomTour3D / Sekai / 目标场地)"] -->|NF 调用：DINOv2 patch + 动作查询| MM
  TRAJ["带轨迹导航数据 (R2R/RxR 源回放)"] -->|Policy 调用：轨迹 + 未来占位符| MM
  MM -->|部署仅跑 Policy| WP["局部路径 (Euler k_s 步) → 底层执行"]
```

## 源码运行时序图

**不适用**（截至 2026-12-28 原文未公布项目页或公开仓库）。

## 实验与评测

- **连续 VLN（纯 RGB，val-unseen）**：R2R-CE **59.8% SR / 54.7% SPL**；RxR-CE **63.6% SR / 52.5% SPL**（等预算仅加 NF 从 58.9/47.9 升至 60.4/50.1，再加额外视频达 63.6/52.5）。
- **PointGoal（纯前视 RGB + 相对目标）**：Sys1-PG Home **77.4% / 70.2%**（超越含深度基线 InternVLA-N1 60.0% / NavDP 60.3%）；VLNVerse-PG-NPC 动态障碍下 **81.1% / 78.5%**（Drop 仅 5.9 pp vs NavDP 11.7 pp）。
- **目标场景无轨迹 NF 适配（VLNVerse val-unseen）**：Fine-grained SR/SPL 由 60.1/48.5 → **67.0/60.4**（+6.91/+11.88 pp），Coarse-grained 由 35.1/30.3 → **42.2/36.4**（+7.07/+6.04 pp）；若再加域内动作则达 79.5% / 63.4%。3DGS 真实场景 600 回合 58.33%→64.33%（真机定性 3/10→6/10）。
- **核心消融**：共享预测器全面优于独立双 DiT（RxR-CE **63.6** vs 59.0，Verse-F **67.0** vs 63.4）；在 P+NF 上再加前向动力学 FD 反令 Verse-F 暴跌 **12.5 pp**；DINOv2（63.6）优于 Qwen3-VL（61.0）与 SigLIP2（59.7）；TDHS（63.6）优于纯时间（60.6）与纯多样性（56.9）。

## 与其他工作对比

- 相比 **FutureNav / UniNav**：重点验证「任务+历史条件 × 共享双流预测器 × 无轨迹目标场地离线 NF 适配」的协同增益，而非仅做多任务预训练。
- 相比 [Act by Drawing](paper-act-by-drawing.md) 与 [GoWAM](paper-gowam.md)：面向移动导航而非桌面操作，预测目标选 DINOv2 特征网格而非像素帧。

## 工程实践

- **关键发现（表 9）**：当前帧输入保留 patch 细节至关重要（Patch→Pool 63.8/52.6 vs Pool→Pool 61.8/51.2），而未来目标本身用 Pool 甚至与 Patch 持平。
- **避坑**：目标场地视频适配必须保留源轨迹回放，否则会遗忘动作接口。

## 局限与风险

- 粗粒度指令（VLNVerse Coarse）零动作适配下仅 42.2%，远低于加域内动作监督后的 63.4%。
- 实机实验仅为定性演示（10 回合级别），尚未形成独立定量真机基准；适配属于**离线**目标场地暴露，并非测试期在线学习。
- 尚未公开代码与权重。

## 结论

**一句话总判：导航模型迁新场地不必重采轨迹；用共享双流 MMDiT 把「沿途视频特征预测」绑在动作主干上，就能靠无标注巡游录像低成本提点。**

1. **共享预测器才是增益开关**：拆成两个独立 DiT 立刻掉 3.6–4.6 pp。
2. **慎加动作条件前向动力学（FD）**：需要动作标签且在跨域场景（VLNVerse）重挫泛化（-12.5 pp）。
3. **当前帧要保空间细节**：DINOv2 patch 网格优于 SigLIP2 与 Qwen3-VL 特征。
4. **历史采样别偏科**：TDHS 近因+多样性缺一不可。

## 关联页面

- [世界–动作模型](../concepts/world-action-models.md)
- [视觉–语言导航](../tasks/vision-language-navigation.md)
- [生成式世界模型](../methods/generative-world-models.md)
- [具身智能年末 39 项目技术地图](../overview/embodied-ai-year-end-39-projects-technology-map.md)

## 参考来源

- [NaviWAM 论文全文归档（arXiv:2612.30565）](../../sources/papers/naviwam-arxiv-2612-30565.md)
- [具身智能研究室年末 39 项目盘点](../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 推荐继续阅读

- [NaviWAM arXiv 原文](https://arxiv.org/abs/2612.30565)
