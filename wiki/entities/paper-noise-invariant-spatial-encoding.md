---
type: entity
project_id: noise-invariant-spatial-encoding
tags:
  - paper
  - vla
  - policy-learning
status: complete
updated: 2026-12-12
arxiv: "2610.24674"
project: https://nise-robotics.github.io/
related:
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../methods/reinforcement-learning.md
  - ../overview/embodied-station-2026-11-01-56-papers-technology-map.md
sources:
  - ../../sources/papers/health-next500-435-noise-invariant-spatial-encoding.md
  - ../../sources/papers/noise_invariant_spatial_encoding_arxiv_2610_24674.md
  - ../../sources/sites/noise-invariant-spatial-encoding.md
  - ../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md
summary: "Noise-Invariant Spatial Encoding（arXiv:2610.24674）：NISE结合跨视角监督和带位置不确定性的注意力，应对缺失深度与错误表面；仿真及透明、反光物体真机验证，但多视角共同错误仍难消除。"
original: ../../sources/papers/health-next500-435-noise-invariant-spatial-encoding.md
---

# Noise-Invariant Spatial Encoding（arXiv:2610.24674）

**Noise-Invariant Spatial Encoding**（*Noise-Invariant Spatial Encoding for 3D Manipulation Policies under Depth Corruption*，[arXiv:2610.24674](https://arxiv.org/abs/2610.24674)，[项目页](https://nise-robotics.github.io/)）来自 [具身智能小站 2026-11-01 盘点](../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md)，属「VLA 与策略学习」组。

## 一句话定义

**NISE结合跨视角监督和带位置不确定性的注意力，应对缺失深度与错误表面；仿真及透明、反光物体真机验证，但多视角共同错误仍难消除。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Noise-Invariant Spatial Encoding | Noise-Invariant Spatial Encoding for 3D Manipulation Policies under Depth Corruption | 本文方法 / 基准的简称 |
| 3D | 3D | 三维 |

## 为什么重要

- 深度不可靠时，动作别把坐标当真值。
- 开源结论：**项目页未列 GitHub**（步骤 2.5，2026-11-01）。项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
- 同期同组工作见 [动态评测、技能编译与环境潜变量适配：具身智能小站 11-01 期 56 篇阅读坐标](../overview/embodied-station-2026-11-01-56-papers-technology-map.md)。

## 流程总览

```mermaid
flowchart TD
  A["多视角 RGB-D（含可能被破坏的深度）"] --> B["冻结 ViT 视觉骨干 + 可训练 DPT 风格头"]
  B --> C["共享空间特征图"]
  C --> D["按观测深度反投影，给每个 scene token 赋 3D 坐标"]
  D --> E["GM3A：高斯边缘化 3D 注意力，逐 token 坐标不确定性衰减位置频带，学习残差"]
  E --> F["动作专家（扩散）+ 本体感知"]
  F --> G["动作输出"]
  C -. "仅训练" .-> H["跨视角几何头 GCVSS"]
  I["标定后的源视角带噪深度前向 warp 到目标视角"] -. "仅训练" .-> J["掩码 L1 损失 L_geo"]
  H -.-> J
  J -. "反向塑形共享特征" .-> C
  E -. "仅训练" .-> K["L_reg 约束衰减系数贴近解析先验"]
  L["总损失 = L_policy + λ_geo L_geo + λ_reg L_reg"]
  J -.-> L
  K -.-> L
  F -.-> L
  M["部署：移除几何头，无需干净深度或深度补全"]
  G --- M
```

图依据：论文 §3.1–3.4 / Fig.2。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.24674](https://arxiv.org/abs/2610.24674) |
| **开源** | **项目页未列 GitHub** |
| **要点** | NISE结合跨视角监督和带位置不确定性的注意力，应对缺失深度与错误表面；仿真及透明、反光物体真机验证，但多视角共同错误仍难消除。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

## 源码运行时序图

**不适用（项目页未列 GitHub）** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [动态评测、技能编译与环境潜变量适配：具身智能小站 11-01 期 56 篇阅读坐标](../overview/embodied-station-2026-11-01-56-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**深度不可靠时，动作别把坐标当真值：NISE结合跨视角监督和带位置不确定性的注意力，应对缺失深度与错误表面；仿真及透明、反光物体真机验证，但多视角共同错误仍难消除。**

1. 开源边界：**项目页未列 GitHub** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
2. 核心机制：NISE结合跨视角监督和带位置不确定性的注意力，应对缺失深度与错误表面；仿真及透明、反光物体真机验证，但多视角共同错误仍难消除。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

实际验收须记录传感器故障类型和程度，不能以干净深度平均代表抗干扰。

## 局限与风险

结果依赖注噪模型和所选模拟任务，未证明真实传感器各种掉线、遮挡的鲁棒性。

## 一手资料复核

表 1 是干净深度下 PerAct-18 逐任务；表 2 把轻度、饱和深度破坏与干净对照分开；表 3 固定冻结视觉编码器作消融。

结果依赖注噪模型和所选模拟任务，未证明真实传感器各种掉线、遮挡的鲁棒性。

## 关联页面

- [vla](../methods/vla.md)
- [imitation-learning](../methods/imitation-learning.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)
- [embodied-station-2026-11-01-56-papers-technology-map](../overview/embodied-station-2026-11-01-56-papers-technology-map.md)

## 参考来源

- [一手资料与原文核对](../../sources/papers/health-next500-435-noise-invariant-spatial-encoding.md)

- [noise_invariant_spatial_encoding_arxiv_2610_24674.md](../../sources/papers/noise_invariant_spatial_encoding_arxiv_2610_24674.md)
- [wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md](../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md)
- [arXiv:2610.24674](https://arxiv.org/abs/2610.24674)
- [arXiv PDF](https://arxiv.org/pdf/2610.24674)：已通读方法部分（实验与附录以略读为准）：深度噪声传播、GCVSS、GM3A 与训练/部署（§3.1–3.4）

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.24674)
- [项目页](https://nise-robotics.github.io/)
