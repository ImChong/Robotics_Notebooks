---
type: entity
tags: [nvidia, gear, embodied-ai, foundation-models, humanoid, vla, reinforcement-learning, agent, stanford]
status: complete
updated: 2026-12-30
related:
  - ./nvidia-gear-lab.md
  - ./paper-hrl-stack-34-gr00t-n1.md
  - ./gr00t-wholebodycontrol.md
  - ./zhengyi-luo.md
  - ./tairan-he.md
  - ./nvidia-sonic.md
  - ../methods/egoscale.md
  - ../methods/enpire.md
  - ../methods/aspire.md
  - ../methods/vla.md
  - ../concepts/foundation-policy.md
  - ../concepts/reward-design.md
sources:
  - ../../sources/sites/jim-fan.md
summary: "范林熹（Linxi Jim Fan）在 NVIDIA Research 从事通才智能体研究，与 Yuke Zhu 共同领导 GEAR。个人工作涉及 Voyager、MineDojo、Eureka、VIMA 及人形机器人研究。"
original: ../../sources/sites/jim-fan.md
---

# Linxi "Jim" Fan（范林熹）

## 一句话定义

**Linxi "Jim" Fan** 是 NVIDIA Research 高级研究科学家，与 [Yuke Zhu](https://yukezhu.me/) 共同领导 [NVIDIA GEAR Lab](./nvidia-gear-lab.md)，研究虚拟环境智能体与物理世界的具身基础模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| GEAR | Generalist Embodied Agent Research | NVIDIA 具身通才智能体研究组，Fan 与 Zhu 共同领导 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略，GR00T 等方向的核心范式 |
| LLM | Large Language Model | 大语言模型，Voyager/Eureka 等 agent 与奖励设计的关键组件 |
| RL | Reinforcement Learning | 通过与环境交互学习策略，贯穿 SURREAL、SECANT 与机器人训练栈 |
| Sim2Real | Simulation to Real | 把仿真策略迁移真机，GEAR 人形管线（SONIC、ASAP 等）的常见工程目标 |

## 为什么重要

- **GEAR 组的「人物锚点」**：本库多条 **人形 VLA、WBC、真机 autoresearch、人视频 scaling** 页面（如 [GR00T N1](./paper-hrl-stack-34-gr00t-n1.md)、[SONIC](./nvidia-sonic.md)、[EgoScale](../methods/egoscale.md)、[ENPIRE](../methods/enpire.md)）共享 GEAR 署名网络；理解 Fan 的公开议程有助于判断 **哪些工作是同一研究组长期主线、哪些是合作外延**。
- **「通才 agent」叙事的一致提出者**：个人站与 GEAR 门户均强调 *generally capable agents in many worlds, virtual and real*——把 **Minecraft agent、LLM 奖励设计、多模态 manipulation、人形 foundation model** 视为同一问题族的不同实例，而非孤立项目。
- **研究主题入口**：用 Voyager、MineDojo、Eureka、VIMA 看虚拟环境和操作的研究脉络，用 GR00T、EgoScale 与 HumanoidMimicGen 跟进机器人基础模型与数据生成。

## 核心信息

| 字段 | 内容 |
|------|------|
| 机构与研究职责 | NVIDIA Research 机构档案列 Senior AI Research Scientist。个人主页另列 Lead of AI Agents Initiative。 |
| 研究组 | [NVIDIA GEAR Lab](./nvidia-gear-lab.md)（与 Yuke Zhu 共同领导） |
| 教育 | Stanford Ph.D. in CS（Fei-Fei Li）；Columbia B.A.（2016 Valedictorian） |
| 公开使命 | 在物理世界（机器人）与虚拟世界（游戏、仿真）构建通才具身智能体 |

## 职业与研究脉络（归纳）

1. **早期（Columbia → Baidu → OpenAI → MILA）**：语音（DeepSpeech 2）、半监督学习（Ladder Network）、**OpenAI 首位实习生** 时期共同设计 **World of Bits**（像素级 web agent，ICML 2017）——早于 OpenAI 后期 LLM 主线，但预示 **「环境即接口」的 agent 范式**。
2. **Stanford 博士（2016–2021）**：在 Fei-Fei Li 组推进 **视觉 agent 规模化训练与部署**；博士论文 *Training and Deploying Visual Agents at Scale*；产出 SURREAL（分布式 RL）、SECANT（零样本视觉策略泛化）、iGibson 等 **仿真 infra + policy learning** 组合。
3. **NVIDIA Research（2021–至今）**：领导 **MineDojo**（NeurIPS 2022 Outstanding Paper）、**Voyager**、**Eureka**、**VIMA** 等 **Foundation Agents / 多模态 manipulation** 标志性工作；与 GEAR 团队推进 **GR00T N1、SONIC、EgoScale、ENPIRE、ASPIRE** 等 **通用人形与真机闭环** 系统论文。

## 代表性工作轴（技术向）

```mermaid
flowchart TB
  fan["Jim Fan 研究轴"]
  virtual["虚拟世界通才 Agent"]
  physical["物理世界通才机器人"]
  bridge["共享技术栈"]

  fan --> virtual
  fan --> physical
  virtual --> v1["Voyager · MineDojo"]
  virtual --> v2["LLM 规划 / 终身学习"]
  physical --> p1["GR00T · Open X-Embodiment"]
  physical --> p2["SONIC · EgoScale · ENPIRE"]
  bridge --> b1["大规模仿真 · 合成数据"]
  bridge --> b2["多模态基础模型 · VLA"]
  virtual --> bridge
  physical --> bridge
```

| 轴线 | 代表工作 | 本库入口 |
|------|----------|----------|
| **Foundation Agents（游戏/仿真）** | Voyager、MineDojo | [NVIDIA GEAR Lab](./nvidia-gear-lab.md) Featured；单篇待深读 ingest |
| **LLM × RL / 奖励** | Eureka | [Reward Design](../concepts/reward-design.md) |
| **多模态 manipulation** | VIMA、Open X-Embodiment | [VLA](../methods/vla.md) |
| **人形通才基础模型** | GR00T N1、SONIC | [GR00T N1](./paper-hrl-stack-34-gr00t-n1.md)、[SONIC](./nvidia-sonic.md) |
| **真机策略开发闭环** | ENPIRE、ASPIRE | [ENPIRE](../methods/enpire.md)、[ASPIRE](../methods/aspire.md) |
| **人类视频与训练数据** | EgoScale、HumanoidMimicGen | [EgoScale](../methods/egoscale.md)、[HumanoidMimicGen](./paper-humanoidmimicgen.md) |

## GEAR 合作者网络（本库已索引）

GEAR 的论文可从研究组门户逐篇查到个人署名。阅读人员职责时，区分论文当时的署名机构和人物档案的当前任职。

## 核心机制

范林熹（Linxi Jim Fan）在 NVIDIA Research 从事通才智能体研究，与 Yuke Zhu 共同领导 GEAR。个人工作涉及 Voyager、MineDojo、Eureka、VIMA 及人形机器人研究。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区或局限

- **头衔与研究组角色**：个人页补充计划职责，NVIDIA 人物页给出研究职称，GEAR 门户确认共同领导。
- **高引用 ≠ 机器人主线**：Scholar 最高引用含 **DeepSpeech 2** 等语音工作，属于早期实习经历；**具身智能相关应以 2018 年后视觉 agent / GEAR 论文为主**。
- **项目署名**：个人 Featured 与 GEAR 首页覆盖部分文章。按机构论文页查新项目署名与发布日期。

## 关联页面

- [NVIDIA GEAR Lab](./nvidia-gear-lab.md)
- [GR00T N1 论文实体](./paper-hrl-stack-34-gr00t-n1.md)
- [GR00T-WholeBodyControl](./gr00t-wholebodycontrol.md)
- [SONIC（规模化运动跟踪）](./nvidia-sonic.md)
- [EgoScale](../methods/egoscale.md)
- [ENPIRE](../methods/enpire.md)
- [ASPIRE](../methods/aspire.md)
- [VLA](../methods/vla.md)
- [Foundation Policy](../concepts/foundation-policy.md)
- [Reward Design](../concepts/reward-design.md)
- [Zhengyi Luo（罗正宜）](./zhengyi-luo.md)
- [Tairan He（何泰然）](./tairan-he.md)

## 参考来源

2026-12-30 复核。核对 NVIDIA 人物档案、个人主页、GEAR 门户和 HumanoidMimicGen 的机构署名。

- [Jim Fan 个人主页与机构档案原始资料](../../sources/sites/jim-fan.md)

## 推荐继续阅读

- [GEAR 研究组门户](https://research.nvidia.com/labs/gear/)
- [个人主页](https://jimfan.me/)
- [Google Scholar](https://scholar.google.com/citations?user=sljtWIUAAAAJ&hl=en)
- [Voyager 项目页](https://voyager.minedojo.org/)
- [MineDojo 项目页](https://minedojo.org/)
