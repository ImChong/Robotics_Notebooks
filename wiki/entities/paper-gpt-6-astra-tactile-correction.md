---
type: entity
project_id: gpt-6-astra-tactile-correction
tags:
  - paper
  - tactile
  - manipulation
status: complete
updated: 2027-01-02
arxiv: "2610.28457"
project: https://gpt-as-tactile-policy.github.io/
related:
  - ../methods/robotic-manipulation-systems.md
  - ../concepts/tactile-sensing.md
  - ../concepts/contact-rich-manipulation.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-10-31-50-papers-technology-map.md
original: ../../sources/papers/gpt_6_astra_tactile_correction_arxiv_2610_28457.md
sources:
  - ../../sources/papers/gpt_6_astra_tactile_correction_arxiv_2610_28457.md
  - ../../sources/sites/gpt-6-astra-tactile-correction.md
  - ../../sources/blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md
summary: "GPT-6 Astra Tactile Correction（arXiv:2610.28457）：将专家示范整理成任务指导与触觉参照，再由冻结多模态模型闭环出动作；在五项UniVTAC仿真任务比较策略，效果依赖示范和观测接口。"
authors:
  - "Ziyong Wang"
  - "Yupei Lin"
  - "Runxuan Huang"
  - "Liang Lin"
  - "Dongyu Zhang"
  - "Guangrun Wang"
---

# GPT-6 Astra Tactile Correction（arXiv:2610.28457）

**GPT-6 Astra Tactile Correction**（*GPT-6-Astra Understands Touch and Outperform Vision–Tactile–Language–Action Models*，[arXiv:2610.28457](https://arxiv.org/abs/2610.28457)，[项目页](https://gpt-as-tactile-policy.github.io/)）来自 [具身智能小站 2026-10-31 盘点](../../sources/blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md)，属「触觉与精细操作」组。

> 署名核对（2027-01-02）：[arXiv:2610.28457v1 作者元数据](https://arxiv.org/abs/2610.28457v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**将专家示范整理成任务指导与触觉参照，再由冻结多模态模型闭环出动作；在五项UniVTAC仿真任务比较策略，效果依赖示范和观测接口。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| GPT-6 Astra Tactile Correction | GPT-6-Astra Understands Touch and Outperform Vision–Tactile–Language–Action Models | 本文方法 / 基准的简称 |

## 为什么重要

- 用示范经验指导触觉纠错。
- 开源结论：**待发布**（步骤 2.5，2026-10-31）。项目页 HTTP 200，Code 标 Coming soon（curl 扫描）。
- 同期同组工作见 [单图重建仿真、VLA 适配评测与跨形态世界模型：具身智能小站 10-31 期 50 篇阅读坐标](../overview/embodied-station-2026-10-31-50-papers-technology-map.md)。

## 流程总览

```mermaid
flowchart TD
  DEMO["专家示范 D_expert<br/>视觉 + 触觉序列、机器人状态、专家动作"] --> OFF["离线：GPT-6-Astra 联合分析<br/>接触变化、物体运动、任务进展"]
  OFF --> K["文本 Task Skill K_τ<br/>目标、操作原则、阶段转换依据、受阻纠正策略"]
  OFF --> E["触觉参考集 E_τ^tac"]
  K --> C["固定任务上下文 C_τ = (K_τ, E_τ^tac)"]
  E --> C
  OBS["观测 o_t：场景/腕部 RGB + 本体状态 + 左右指触觉<br/>(触觉图、压入深度统计、标记点位移)"] --> POL
  C --> POL["GPT-6-Astra 策略 π_θ（参数固定）<br/>a_t ~ π(· | 指令 ℓ, C_τ, o_t, 历史 H_t)"]
  POL --> CHK["检查指令边界与格式"]
  CHK --> IK["通用 IK 控制器执行 1–5 个控制步"]
  IK --> NEW["新观测 o_t+1 并写入历史 H_t"]
  NEW --> POL
```

图依据：论文 §3.1 / §3.2 / §3.3 / §3.4 与 Fig. 1A。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.28457](https://arxiv.org/abs/2610.28457) |
| **开源** | **待发布** |
| **要点** | 将专家示范整理成任务指导与触觉参照，再由冻结多模态模型闭环出动作；在五项UniVTAC仿真任务比较策略，效果依赖示范和观测接口。 |
| **文内指标** | 以下判断以固定版本原文为准，协议与数字列于对比小节。 |

## 源码运行时序图

**不适用（待发布）** — 项目页 HTTP 200，Code 标 Coming soon（curl 扫描）。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 以下判断以固定版本原文为准，协议与数字列于对比小节。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

表 2 是 UniVTAC 五项仿真任务共 500 固定回合：任务均值 93.8%，N0-VTLA 为 96.2%，N0-TWAM 为 84.6%；表 3 的 99% 对 31% 只是 Insert Hole 单项触觉消融。

- 横向索引见 [单图重建仿真、VLA 适配评测与跨形态世界模型：具身智能小站 10-31 期 50 篇阅读坐标](../overview/embodied-station-2026-10-31-50-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**用示范经验指导触觉纠错：将专家示范整理成任务指导与触觉参照，再由冻结多模态模型闭环出动作；在五项UniVTAC仿真任务比较策略，效果依赖示范和观测接口。**

1. 开源边界：**待发布** — 项目页 HTTP 200，Code 标 Coming soon（curl 扫描）。
2. 核心机制：将专家示范整理成任务指导与触觉参照，再由冻结多模态模型闭环出动作；在五项UniVTAC仿真任务比较策略，效果依赖示范和观测接口。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

在相同仿真动作接口固定专家说明，分别记录探测、接触失配与恢复决策，不把少训练当作没有专家经验输入。

## 局限与风险

评测是仿真且依赖人工整理原则；未由该样本证明真机接触安全，也不能把唯一任务的去触觉差距推及其余任务。

## 关联页面

- [模仿学习](../methods/imitation-learning.md) — 延伸阅读，理解示范数据如何用于策略训练。
- [tactile-sensing](../concepts/tactile-sensing.md)
- [contact-rich-manipulation](../concepts/contact-rich-manipulation.md)
- [manipulation](../tasks/manipulation.md)
- [embodied-station-2026-10-31-50-papers-technology-map](../overview/embodied-station-2026-10-31-50-papers-technology-map.md)

## 参考来源

- [gpt_6_astra_tactile_correction_arxiv_2610_28457.md](../../sources/papers/gpt_6_astra_tactile_correction_arxiv_2610_28457.md)
- [wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md](../../sources/blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md)
- [arXiv:2610.28457](https://arxiv.org/abs/2610.28457)
- [arXiv PDF](https://arxiv.org/pdf/2610.28457)：已通读方法部分（实验与附录以略读为准）：§3 方法（3.1–3.4）、§4 实验（含 Insert Hole 定性分析）

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.28457)
- [项目页](https://gpt-as-tactile-policy.github.io/)
