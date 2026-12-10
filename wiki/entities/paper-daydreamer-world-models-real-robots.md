---
type: entity
tags: [paper, world-models, survey-curated, embodied-wm-six-routes]
status: complete
updated: 2026-12-10
arxiv: "2206.14176"
related:
  - ../overview/embodied-wm-six-routes-technology-map.md
  - ../overview/embodied-wm-route-learning.md
  - ../methods/generative-world-models.md
  - ../concepts/world-action-models.md
sources:
  - ../../sources/papers/daydreamer_arxiv_2206_14176.md
  - ../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md
summary: "DayDreamer（具身世界模型六路线专题）：世界模型直接在真实机器人上训练策略，无需仿真。"
original: ../../sources/papers/daydreamer_arxiv_2206_14176.md
---

# DayDreamer

**DayDreamer** 收录于 [具身智能研究室 · 具身世界模型六路线综述](https://mp.weixin.qq.com/s/mmIJRp9g6NqblMCjd9D5GQ) **学习主导型** 段。本页为知识库 **策展编译** 详情节点；量化指标以原文 PDF / 项目页为准。

## 一句话定义

世界模型直接在真实机器人上训练策略，无需仿真。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 根据状态与动作预测未来观测/状态 |
| WAM | World Action Model | 联合未来与动作生成的具身策略 |
| MPC | Model Predictive Control | 滚动时域优化选动作 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |

## 为什么重要

- 属于六路线 taxonomy 的 **学习主导型**：预测结果被用于 **训练时在想象经验中优化另一套策略。**
- 与 [六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md) 中同段工作对照阅读，避免与 WAM/评估/记忆类节点混淆。

## 流程总览

```mermaid
flowchart LR
  ROB["真实机器人<br/>(actor 线程计算动作并交互)"] --> RB["Replay buffer"]
  RB --> WM["世界模型 RSSM<br/>Encoder 融合多传感器 → 隐表征 z_t<br/>Dynamics 预测 / Decoder 重建 / Reward 网络"]
  WM --> IMG["隐空间想象 rollout<br/>(H = 16 步, 无需解码观测)"]
  IMG --> AC["Actor π(a|s) + Critic v(s)<br/>(λ-return)"]
  AC --> ACT["更新后的策略"]
  ACT --> ROB
```

图依据：论文 §2 Approach / Fig.2（整体流水线）、Fig.3（世界模型与行为学习）。

## 核心信息

| 项 | 内容 |
|----|------|
| **路线** | 学习主导型 |
| **出处** | [arXiv:2206.14176](https://arxiv.org/abs/2206.14176) |
| **文内角色** | 世界模型直接在真实机器人上训练策略，无需仿真。 |

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 结论

**DayDreamer 在六路线框架下的读法：先看预测输出被谁消费，再看是否改善真实行动——而非只看网络新旧或画面观感。**

- 归入 **学习主导型** 的判断标准是 **闭环职责**，不是模型架构标签。
- 与同路线邻接工作对照时，优先比较 **动作条件性、物理一致性与部署接口**。
- 细节数字与开源状态以原文为准；本页服务图谱导航与交叉引用。

## 实验与评测

- **本页无量化数字**：六路线综述只给出该工作在 taxonomy 中的定位，未转述实验表格；成功率、消融与实机协议以 [arXiv:2206.14176](https://arxiv.org/abs/2206.14176) 为准。
- **该路线该看的指标**：样本效率（真机 / 仿真交互量）与想象训练后的真机迁移成功率。
- **综述的评价取向**：按文内判断「评价从画质转向行动效用」，读实验时先问预测是否改善了真实执行，再看画面观感（见 [六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md)）。

## 与其他工作对比

- **同路线邻接工作**（综述 **学习主导型** 段）：[Dreamer](./paper-dreamer-latent-imagination.md)、[DreamerV3](./paper-shenlan-wm-13-dreamerv3.md)、[GR00T-Dreams](./paper-gr00t-dreams-synthetic-trajectories.md)。
- **对照要点**：DayDreamer 把 Dreamer 的想象训练直接搬到 **真机在线学习**；GR00T-Dreams 一类是先 **离线生成轨迹再训练**——前者的瓶颈是真机安全与磨损，后者是生成数据的动作可执行性。
- **跨路线区分**：学习主导型的闭环职责是「训练时用想象经验训练策略」；与其他路线的分界是 **预测结果被谁消费**，不是模型架构或参数量。定量对照回到各自原文，本页不做跨论文数字拼接。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [具身世界模型六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md)
- [学习主导型 分类 hub](../overview/embodied-wm-route-learning.md)
- [Generative World Models](../methods/generative-world-models.md)
- [World Action Models](../concepts/world-action-models.md)
- [Model-Based RL（基于模型的强化学习）](../methods/model-based-rl.md) — 把真机交互、学习动态模型与想象中的策略训练区分为三个环节。

## 参考来源

- [daydreamer_arxiv_2206_14176](../../sources/papers/daydreamer_arxiv_2206_14176.md)
- [wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md](../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md)
- [arXiv PDF](https://arxiv.org/pdf/2206.14176)：已通读方法部分（实验与附录以略读为准）：§1 引言（略读）、§2 Approach（World Model Learning、Actor Critic Learning、Fig.2–3）；实验仅略读

## 推荐继续阅读

- [arXiv:2206.14176](https://arxiv.org/abs/2206.14176)
