---
type: query
tags: [history, embodied-ai, vla, imitation-learning, reinforcement-learning, scaling, google-deepmind, ted-xiao]
status: complete
updated: 2026-12-10
summary: "把『存在性证明 / 基础模型 / Scaling』当作阅读透镜：串联 QT-Opt→SayCan/RT/DIAL/OXE→Gemini 与社区评测，事实以论文与官方发布为准；组织叙事单独标注来源。"
sources:
  - ../../sources/blogs/ted_xiao_embodied_three_eras_primary_refs.md
  - ../../sources/papers/rl_foundation_models.md
  - ../../sources/papers/agi_to_asi_arxiv_2606_12683.md
related:
  - ../entities/paper-from-agi-to-asi.md
  - ../concepts/foundation-policy.md
  - ../concepts/deep-rl-game-milestones.md
  - ../concepts/open-x-embodiment.md
  - ../methods/vla.md
  - ../methods/qt-opt.md
  - ../methods/bc-z.md
  - ../methods/mt-opt.md
  - ../methods/learning-from-play-lmp.md
  - ../methods/cyclegan-sim2real.md
  - ../entities/paper-saycan.md
  - ../methods/robotics-transformer-rt-series.md
  - ../methods/dial-instruction-augmentation.md
  - ../entities/paper-octo.md
  - ../methods/roboarena.md
  - ../entities/gemini-robotics.md
  - ../entities/generalist-ai-robotics.md
  - ../methods/imitation-learning.md
  - ../methods/reinforcement-learning.md
  - ../concepts/embodied-scaling-laws.md
original: ../../sources/blogs/ted_xiao_embodied_three_eras_primary_refs.md
---

> **Query 产物**：本页由以下问题触发：「围绕 Ted Xiao 访谈编译稿中出现的机器人学习话题，能否用一手文献串联成可维护的知识索引？」  
> 综合来源：[Foundation Policy](../concepts/foundation-policy.md)、[VLA](../methods/vla.md)、[Imitation Learning](../methods/imitation-learning.md)、[Reinforcement Learning](../methods/reinforcement-learning.md)、[Embodied Scaling Laws](../concepts/embodied-scaling-laws.md)、以及 [`ted_xiao_embodied_three_eras_primary_refs.md`](../../sources/blogs/ted_xiao_embodied_three_eras_primary_refs.md) 中的论文指针。

# 机器人学习「三个时代」：叙事透镜与一手文献

## 一句话定义

**机器人学习「三个时代」：叙事透镜与一手文献**：把『存在性证明 / 基础模型 / Scaling』当作阅读透镜：串联 QT-Opt→SayCan/RT/DIAL/OXE→Gemini 与社区评测，事实以论文与官方发布为准；组织叙事单独标注来源。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| OXE | Open X-Embodiment | 跨形态机器人的大规模操作数据集 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| DQN | Deep Q-Network | 深度 Q 网络，深度强化学习里程碑算法 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| BC | Behavior Cloning | 将状态映射到动作的监督式模仿，易受分布偏移影响 |
| VLM | Vision-Language Model | 视觉-语言多模态理解模型，VLA 的上游 |
| RT-2 | Robotics Transformer 2 | 将 web 规模 VLM 能力迁移到机器人控制的代表工作 |
| AI | Artificial Intelligence | 人工智能 |

## 使用方式（重要）

中文媒体编译稿与口述访谈适合作为**动机与术语地图**，其中涉及的数字、内部代号与因果陈述可能无法逐条核验。本页把编译稿里的技术名词压成三条**阅读轴线**，每条轴线只承接可在 arXiv / 机构博客上复核的实体；完整书目见 [`sources/blogs/ted_xiao_embodied_three_eras_primary_refs.md`](../../sources/blogs/ted_xiao_embodied_three_eras_primary_refs.md)。

---

## 轴线 I — 存在性证明：连续控制里的端到端学习能否落地

- **游戏侧先例**：[深度强化学习游戏里程碑](../concepts/deep-rl-game-milestones.md)（DQN / AlphaGo）说明离散动作与高维观测下的端到端可行性，但与连续关节控制不可混为一谈。
- **真实机械臂规模化 RL**：[QT-Opt](../methods/qt-opt.md) 把异策 Q 学习与大规模真实抓取数据结合；视觉域对齐常讨论 [CycleGAN Sim2Real](../methods/cyclegan-sim2real.md)。
- **并行探索**：[BC-Z](../methods/bc-z.md)、[MT-Opt](../methods/mt-opt.md)、[Learning from Play](../methods/learning-from-play-lmp.md) 覆盖语言条件模仿、多任务 RL 与非结构化玩耍数据。
- **事后重标记谱系**：[HER](../methods/her.md) 与语言侧的 [DIAL](../methods/dial-instruction-augmentation.md)（VLM 指令增强）形成跨模态对照。

**知识库延伸**：[模仿学习](../methods/imitation-learning.md)、[强化学习](../methods/reinforcement-learning.md)、[Sim2Real](../concepts/sim2real.md)。

---

## 轴线 II — 基础模型：把外部多模态智能接入机器人策略

- **规划 + affordance**：[SayCan](../entities/paper-saycan.md) 用语言模型生成候选子任务并用价值估计约束可行性。
- **策略侧 Transformer / VLA**：[Robotics Transformer（RT-1 / RT-2）](../methods/robotics-transformer-rt-series.md) 与总览页 [VLA](../methods/vla.md)。
- **跨本体数据轴**：[Open X-Embodiment](../concepts/open-x-embodiment.md) 连接 [Foundation Policy](../concepts/foundation-policy.md) 与 [Embodied Scaling Laws](../concepts/embodied-scaling-laws.md)。

**知识库延伸**：[Foundation Policy](../concepts/foundation-policy.md)、[VLA](../methods/vla.md)。

---

## 轴线 III — Scaling：评测、数据形态与产业侧闭链叙事

- **宏观连续谱**：DeepMind [*From AGI to ASI*](../entities/paper-from-agi-to-asi.md) 把 **有效算力增长、数据墙、测试时 scaling 与多智能体集体** 放入 **后 AGI** 预测框架——可与本轴线的产业 scaling 叙事前后对照（非时间线承诺）。
- **分布式真实评测**：[RoboArena](../methods/roboarena.md)。
- **闭源模型族**：[Gemini Robotics](../entities/gemini-robotics.md)（以官方博客与技术报告为准；**GR2** 含全身 VLA / ER 2 API / On-Device，见 [发布归档](../../sources/blogs/gemini_robotics_2_whole_body.md)）。
- **开源 generalist**：[Octo](../entities/paper-octo.md)；**商业数据叙事**：[Generalist AI](../entities/generalist-ai-robotics.md)（以公司博客为准，区分论文与市场宣传）。
- **世界模型纵览**：仓库内 [Generative World Models](../methods/generative-world-models.md)、[rl_foundation_models](../../sources/papers/rl_foundation_models.md) 索引。

**知识库延伸**：[Embodied Scaling Laws](../concepts/embodied-scaling-laws.md)、[Data Flywheel](../concepts/data-flywheel.md)。

---

## 口述叙事 vs 可核验结论

编译稿中的「Code Yellowish」「一年半不发论文」「八万七千条轨迹」等属于**组织史叙事**：可与 RT-1 / DIAL 论文中的数据管线对照阅读，但不应单独作为事实条目写进概念定义。若需引用规模数字，优先引用对应论文或官方技术报告中的表格。

---

## 流程与架构图

```mermaid
flowchart LR
    E1["轴线 I: 存在性证明 (端到端连续控制能否落地)"] --> E1A["游戏先例 (DQN / AlphaGo) -> 真实臂规模 RL (QT-Opt) + CycleGAN"]
    E1A --> E1B["并行探索 (BC-Z / MT-Opt / Play) + 重标记 (HER / DIAL)"]
    E1B --> E2["轴线 II: 基础模型 (外部多模态智能接入策略)"]
    E2 --> E2A["规划 + affordance (SayCan) -> Transformer/VLA (RT-1 / RT-2)"]
    E2A --> E2B["跨本体数据轴 (Open X-Embodiment -> Foundation Policy)"]
    E2B --> E3["轴线 III: Scaling (评测、数据形态与产业闭链)"]
    E3 --> E3A["开源/闭源 generalist (Octo / Gemini Robotics) + 世界模型"]
    E3A --> E3B["分布式真实评测 (RoboArena) + Embodied Scaling Laws"]
    E3B --> Audit["核验准则: 口述叙事仅作线索, 事实与规模以论文/官方报告为准"]
```

---

## 为什么重要

- 为机器人学习「三个时代」：叙事透镜与一手文献研究与工程实践提供明确的方法基线、系统边界与可复现参考。
- 与知识库中相关控制、表征及评测体系交叉印证，便于横向比较优劣与适用前提。

## 核心机制

把『存在性证明 / 基础模型 / Scaling』当作阅读透镜：串联 QT-Opt→SayCan/RT/DIAL/OXE→Gemini 与社区评测，事实以论文与官方发布为准；组织叙事单独标注来源。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [Foundation Policy](../concepts/foundation-policy.md)
- [深度强化学习游戏里程碑](../concepts/deep-rl-game-milestones.md)
- [Open X-Embodiment](../concepts/open-x-embodiment.md)
- [VLA](../methods/vla.md)
- [QT-Opt](../methods/qt-opt.md) · [MT-Opt](../methods/mt-opt.md) · [BC-Z](../methods/bc-z.md)
- [Learning from Play](../methods/learning-from-play-lmp.md) · [HER](../methods/her.md) · [CycleGAN Sim2Real](../methods/cyclegan-sim2real.md)
- [SayCan](../entities/paper-saycan.md) · [Robotics Transformer](../methods/robotics-transformer-rt-series.md) · [DIAL](../methods/dial-instruction-augmentation.md)
- [Octo](../entities/paper-octo.md) · [RoboArena](../methods/roboarena.md)
- [Gemini Robotics](../entities/gemini-robotics.md) · [Generalist AI](../entities/generalist-ai-robotics.md)
- [Imitation Learning](../methods/imitation-learning.md) · [Reinforcement Learning](../methods/reinforcement-learning.md) · [Embodied Scaling Laws](../concepts/embodied-scaling-laws.md)

## 参考来源

- [ted_xiao_embodied_three_eras_primary_refs.md](../../sources/blogs/ted_xiao_embodied_three_eras_primary_refs.md)
- [From AGI to ASI 论文摘录（arXiv:2606.12683）](../../sources/papers/agi_to_asi_arxiv_2606_12683.md)
- [rl_foundation_models.md](../../sources/papers/rl_foundation_models.md)

## 推荐继续阅读

- RoboPapers 访谈原视频：https://www.youtube.com/watch?v=etPqBphTgmE
- 触发编译的微信公众号文章（二手综述）：https://mp.weixin.qq.com/s/YJYy7dRGUbykxng2gEt9gw
