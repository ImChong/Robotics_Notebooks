---
type: entity
project_id: fr-vla
tags:
  - paper
  - tactile
  - manipulation
status: complete
updated: 2026-10-31
arxiv: "2610.25981"
project: https://fr-vla.pages.dev/
related:
  - ../concepts/tactile-sensing.md
  - ../concepts/contact-rich-manipulation.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-10-31-50-papers-technology-map.md
sources:
  - ../../sources/papers/fr_vla_arxiv_2610_25981.md
  - ../../sources/sites/fr-vla.md
  - ../../sources/blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md
summary: "FR-VLA（arXiv:2610.25981）：FR-VLA先由视觉语言上下文估计力反馈的重要性，再调节动作侧的力令牌通路；两平台接触任务验证阶段相关门控，细微力控修正仍是难点。"
original:
  - ../../sources/papers/last500-20261212-rank-300.md
---

# FR-VLA（arXiv:2610.25981）

**FR-VLA**（*FR-VLA: Implicit Force Reasoning VLA for Contact-Rich Manipulation*，[arXiv:2610.25981](https://arxiv.org/abs/2610.25981)，[项目页](https://fr-vla.pages.dev/)）来自 [具身智能小站 2026-10-31 盘点](../../sources/blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md)，属「触觉与精细操作」组。

## 一句话定义

**FR-VLA先由视觉语言上下文估计力反馈的重要性，再调节动作侧的力令牌通路；两平台接触任务验证阶段相关门控，细微力控修正仍是难点。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| FR-VLA | FR-VLA: Implicit Force Reasoning VLA for Contact-Rich Manipulation | 本文方法 / 基准的简称 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |

## 工程实践

任务成功和接触期定位为不同指标；控制条件不同不得把感知贡献外推。

## 局限与风险

任务成功和接触期定位为不同指标；控制条件不同不得把感知贡献外推。

## 为什么重要

- 力反馈何时该影响动作。
- 开源结论：**待发布**（步骤 2.5，2026-10-31）。项目页 HTTP 200，未列 GitHub，页面含 soon 字样（脚本扫描）。
- 同期同组工作见 [单图重建仿真、VLA 适配评测与跨形态世界模型：具身智能小站 10-31 期 50 篇阅读坐标](../overview/embodied-station-2026-10-31-50-papers-technology-map.md)。

## 流程总览

```mermaid
flowchart TD
  V["视觉-语言输入（图像 + 指令）+ 可学习 force query tokens<br/>（不携带实测力值）"] --> VLM["VLM：force query 状态 h_t^f"]
  VLM --> PH["相位推断头 P_φ：运动相位分布 p̂_t = softmax"]
  PH --> GATE["力准入信号 g_t^f<br/>由归一化熵衰减的 tanh 门控，带可学习尺度"]
  W["实测 6-DoF 腕力 wrench 历史 W_t<br/>不进入 VLM token 流"] --> FT["Force Tokenizer：VQ-VAE（预训练后冻结）<br/>最近码本项 → FiLM 缩放/平移调制原始力 token"]
  FT --> ATT["动作侧准入条件注意力（VLA-Adapter 式 action bridge）<br/>力 token 分数 + 每头偏置 β_m + g_t^f 后与 self/adapter/vision 分数联合 softmax"]
  GATE --> ATT
  VLM --> ATT
  ATT --> ACT["动作专家输出 H 步 action chunk"]
  LAB["离线相位标签：由 6D wrench 与夹爪状态划分<br/>free / approach / contact"] -.->|"交叉熵 λ_p"| PH
  GT["示范动作 chunk"] -.->|"L1 损失"| ACT
```

图依据：论文 §3.2 / §3.3 / §3.4 与 Fig. 2。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.25981](https://arxiv.org/abs/2610.25981) |
| **开源** | **待发布** |
| **要点** | FR-VLA先由视觉语言上下文估计力反馈的重要性，再调节动作侧的力令牌通路；两平台接触任务验证阶段相关门控，细微力控修正仍是难点。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

## 源码运行时序图

**不适用（待发布）** — 项目页 HTTP 200，未列 GitHub，页面含 soon 字样（脚本扫描）。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [单图重建仿真、VLA 适配评测与跨形态世界模型：具身智能小站 10-31 期 50 篇阅读坐标](../overview/embodied-station-2026-10-31-50-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**力反馈何时该影响动作：FR-VLA先由视觉语言上下文估计力反馈的重要性，再调节动作侧的力令牌通路；两平台接触任务验证阶段相关门控，细微力控修正仍是难点。**

1. 开源边界：**待发布** — 项目页 HTTP 200，未列 GitHub，页面含 soon 字样（脚本扫描）。
2. 核心机制：FR-VLA先由视觉语言上下文估计力反馈的重要性，再调节动作侧的力令牌通路；两平台接触任务验证阶段相关门控，细微力控修正仍是难点。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [视觉–语言–动作模型](../methods/vla.md) — 延伸阅读，理解视觉与语言条件化策略。
- [tactile-sensing](../concepts/tactile-sensing.md)
- [contact-rich-manipulation](../concepts/contact-rich-manipulation.md)
- [manipulation](../tasks/manipulation.md)
- [tactile-sensing](../concepts/tactile-sensing.md)
- [embodied-station-2026-10-31-50-papers-technology-map](../overview/embodied-station-2026-10-31-50-papers-technology-map.md)

## 参考来源

- [fr_vla_arxiv_2610_25981.md](../../sources/papers/fr_vla_arxiv_2610_25981.md)
- [wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md](../../sources/blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md)
- [arXiv:2610.25981](https://arxiv.org/abs/2610.25981)
- [arXiv PDF](https://arxiv.org/pdf/2610.25981)：已通读方法部分（实验与附录以略读为准）：§3 方法（动机、隐式力推理模块、Force Tokenizer 与准入条件注意力、训练目标）、§4 实验

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.25981)
- [项目页](https://fr-vla.pages.dev/)


## 一手证据核对：表 1–5 与真机消融

作者区分接触阶段推断与最终操作成功；五个任务的 58.3% 均值在表 2 分别消融力准入与力表示。

任务成功和接触期定位为不同指标；控制条件不同不得把感知贡献外推。

- [原文核对归档](../../sources/papers/last500-20261212-rank-300.md)。
