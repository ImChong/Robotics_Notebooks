---
type: entity
project_id: nav4manip
tags: [paper, navigation, loco-manipulation, vln, wam, pku, galbot, qwen]
status: complete
updated: 2026-12-10
arxiv: "2611.34655"
project: "https://nav4manip.github.io/"
summary: "Nav4Manip 用真实执行结果训练更适于机械臂操作的导航停靠位，再用更新后的停靠分布重新采集操作轨迹并微调世界动作模型。"
original: ../../sources/papers/nav4manip_arxiv_2611_34655.md
sources:
  - ../../sources/papers/nav4manip_arxiv_2611_34655.md
  - ../../sources/sites/nav4manip.md
related:
  - ../tasks/vision-language-navigation.md
  - ../tasks/loco-manipulation.md
  - ../tasks/manipulation.md
---

# Nav4Manip：从导航到灵巧移动操作的双向协同 / Nav4Manip: From Navigation to Dexterous Mobile Manipulation through Co-Evolution

## 一句话定义

把“到目标附近”改为“停在机械臂看得到、伸得到、能成功操作的位置”；用操作反馈修正导航，再用导航实际停下来形成的分布修正操作策略。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| VLN | Vision-Language Navigation | 按视觉与指令寻找目标、接近和停靠 |
| WAM | World-Action Model | Nav4Manip-M 的下游灵巧操作策略 |
| MTC | Multi-Task Co-Tuning | 联合学习导航行为与操作可行性 |
| RFT | Rejection-Sampling Fine-Tuning | 在通过末端操作验证的较优轨迹上监督微调 |
| RLAIF | Reinforcement Learning from AI Feedback | 执行验证 AI 的反事实修正，再在保留样本上监督更新 |
| ACR | Agentic Counterfactual Refinement | 不更新权重，在推理时另调智能体修正导航 |

## 为什么重要

3 m 内判成功对走廊导航可能够用，却不能证明目标在机械臂工作空间、视野可见、末端能沿合适方向接近。将目标附近的候选停靠位交给操作模块检验，能提供仅用位置误差无法获得的监督。

## 核心原理

1. **把操作可行性变成训练信号。** NAV-N-MANIP 把长程导航和末端抓取放在同一评估协议；Nav4Manip-Pairs 将配对轨迹、操作可行性与可达方向等标注用于联合训练 Nav4Manip-N。
2. **先筛轨迹、再学修正。** RFT 根据停止后的操作结果与路径效率保留较好轨迹。RLAIF 让执行智能体结合观测与失败反馈提出靠近、调航向或绕障后再接近等修正，只保留实际运行有提升的修正；训练损失是对保留动作的监督微调。作者勘误说明两阶段不需要恢复到指定历史状态。
3. **操作模型不是从头和导航同时更新。** 三阶段导航训练时固定 Nav4Manip-M；完成后从新版导航实际停驻点重新采集操作轨迹，再训练 WAM 适配新的交接分布。

```mermaid
flowchart LR
  D["导航数据与配对操作验证"] --> M["导航与操作可行性联合训练"]
  M --> R["闭环采样，按操作结果和路径效率筛选"]
  R --> A["提议反事实修正并通过执行验证"]
  A --> N["监督更新后冻结导航策略"]
  N --> P["从实际停靠位重新采集操作数据"]
  P --> W["后训练操作 WAM"]
  W --> E["分别检查导航、操作及端到端成功"]
```

## 工程实践与评测

| 设置 | 作者报告 | 注意事项 |
|---|---|---|
| NAV-N-MANIP 指令跟随（表 2） | 0.6 m 内成功 71.3%，端到端 56.31% | 对比导航方法均微调并使用同一下游评估接口 |
| NAV-N-MANIP ObjectNav（表 2） | 0.6 m 内成功 71.7%，端到端 48.15% | 不是普通 VLN 3 m 指标 |
| 推理时 ACR → 训练时 RLAIF（表 3/14） | 端到端 47.10% → 52.13%，导航延迟 50.33 → 13.80 s | 固定操作策略的导航实验；缩短的是导航延迟，不是完整工作节拍 |
| 更新操作 WAM（表 16） | 仿真 30% → 52%（100 次）；真机 17% → 30%（30 次） | 单列对照，不与表 2 混作同一总体 |

上线前宜用停靠距离、朝向、目标视野、可达性及操作结果共同评估交接；必要时对失败样例保留可回放的停靠和腕部相机记录。导航路径效率与末端最终交付也应分开报告。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 北京大学（Peking University）、银河通用（Galbot）、通义千问团队（Qwen） |
| 资料 | [arXiv:2611.34655v1](https://arxiv.org/abs/2611.34655)，2026-11-25 |
| 配套 | NAV-N-MANIP 评测、Nav4Manip-Pairs（作者报告 233 小时）配对训练数据、[作者项目与演示](https://nav4manip.github.io/) |

## 与其他工作对比

- 与 [Uni-NaVid](https://arxiv.org/abs/2412.06224) 一类导航策略相比，本论文用下游物理抓取结果影响导航训练，并测更紧的停靠半径和端到端结果，而非只报告近目标成功。
- 与独立训练后直接串接导航和操作不同，表 16 从已训练导航实际停止的位置采样，故改善的是接口分布匹配，不意味着两模块在所有阶段同时优化。

## 结论

移动操作的导航目标应由操作需求定义，而不是只靠米级停靠判定。

- 先把导航停靠与后续具体操作的结果一起记录，避免优化出“到得近但抓不到”的策略。
- 再用真实停靠分布重采操作数据，检查交接处的域差。
- 分别报告导航、执行与全流程成功，保留真机样本数与延迟口径。

## 局限与风险

- 真实场景的核心对照只有 30 次，不能外推到未知平台、目标和部署规模。视频中有人经过的暂停是场景示例，不是通用避障保证。
- 仿真构造、可操作性标注和下游验证器影响学习信号；不同阶段的数字来自不同协议，不能直接相减。
- **源码运行时序图：不适用。** 截至 2026-11-29，作者页有浏览器演示与案例，没有核验到训练/部署代码、模型或完整数据下载。

## 关联页面

- [视觉语言导航](../tasks/vision-language-navigation.md) · [移动操作](../tasks/loco-manipulation.md) · [机器人操作](../tasks/manipulation.md)
- [移动操作纵深路线](../../roadmap/depth-loco-manipulation.md)

## 参考来源

- [论文全文归档](../../sources/papers/nav4manip_arxiv_2611_34655.md)
- [作者项目页和勘误](../../sources/sites/nav4manip.md)

## 推荐继续阅读

- [论文表 2、表 3 和附录表 16](https://arxiv.org/html/2611.34655v1)
- [作者演示与交互案例](https://nav4manip.github.io/)
