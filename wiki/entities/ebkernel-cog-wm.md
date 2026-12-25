---
type: entity
project_id: ebkernel-cog-wm
project: "https://www.ebkernel.com/"
tags: [ebkernel, jepa, world-models, navigation, manipulation, brain-inspired]
status: complete
updated: 2026-12-25
summary: "具脑磐石 Cog-WM 技术报告系列以隐空间预测、结构化时空记忆、规划和动作执行构建分工明确的系统，分别验证 Nav、Manip、LHMM 与 Text-Topo；类脑机制是功能启发，白皮书的低数据、终身学习和低功耗是待验证目标。"
original:
  - ../../sources/sites/ebkernel-cog-wm-1-0.md
  - ../../sources/sites/ebkernel-cog-wm-1-5.md
  - ../../sources/sites/ebkernel-cog-wm-nav-1-1.md
  - ../../sources/sites/ebkernel-cognitive-world-model-whitepaper.md
sources:
  - ../../sources/sites/ebkernel-cog-wm-1-0.md
  - ../../sources/sites/ebkernel-cog-wm-1-5.md
  - ../../sources/sites/ebkernel-cog-wm-nav-1-1.md
  - ../../sources/sites/ebkernel-cognitive-world-model-whitepaper.md
  - ../../sources/sites/ebkernel-cog-wm-lhmm-leaderboard.md
related:
  - ./paper-ebkernel-pave.md
  - ./paper-ebkernel-glam.md
  - ./paper-ebkernel-cog-wm-lhmm.md
  - ./paper-ebkernel-foresight-jepa.md
  - ../methods/agentic-manipulation-policies.md
  - ../tasks/zero-shot-object-navigation.md
  - ../concepts/embodied-semantic-cognitive-map.md
---

# 具脑磐石 EBKernel · Cog-WM 认知世界模型路线

## 一句话定义

具脑磐石把类脑启发的目标调控、结构化记忆、隐空间预测和行动反馈组合成面向导航及操作的 Cog-WM 研究路线；不同任务各有独立模型与验证，不能等同已用统一权重实现全部能力。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| Cog-WM | Cognitive World Model | 类脑认知世界模型系列 |
| JEPA | Joint-Embedding Predictive Architecture | 预测潜在表征 |
| SR | Success Rate / Successor Representation | 评测为成功率；认知地图理论中为后继表征，须看上下文 |
| OVON | Open-Vocabulary Object Navigation | 开放词汇对象导航 |
| SPL | Success weighted by Path Length | 成功兼路径长度 |
| FEP | Free Energy Principle | 自由能原理 |
| Bi-Agent | Brain-inspired Agent | 反馈规划、记忆与技能的系统 |

## 为什么重要

理解控制系统时，重要的不是把所有功能类比脑区，而是明确内容如何存储、哪部分训练、部署时预测是否参与动作选择、实际反馈何时进入地图。在低延迟控制与长程任务之间，这些边界决定如何评测与部署。

| 项目 | 内容 |
| --- | --- |
| 机构 | 上海具脑磐石科技有限公司（EBKernel Technologies） |
| 官方报告 | [Cog-WM 1.0](https://www.ebkernel.com/research/cog-wm-1.0/)、[1.5 与 Bi-Agent](https://www.ebkernel.com/research/cog-wm-1.5/)、[Nav 1.1](https://www.ebkernel.com/research/cog-wm-nav-1.1/) |
| 白皮书 | [产业联盟组织编写的类脑认知世界模型技术白皮书（44页）](https://www.ebkernel.com/assets/cog-wm-whitepaper.pdf) |
| 核验 | 2026-12-25；可公开技术报告、四篇论文与榜单核查；代码、权重和原始评测材料未取得 |

## 核心原理

```mermaid
flowchart TD
 A["感知 / 位姿 / 任务目标"] --> B["目标调控和感知编码"]
 B --> C["真实观测时空记忆"]
 C --> D["预测性表征学习 / 预测与导航计划"]
 D --> E["动作专家与高层规划（按任务配置）"]
 E --> F["环境执行"]
 F --> C
 F --> G["离线经验、预测监督和价值标注"]
 G --> D
 C --> H["Text-Topo 概念关系记忆（Nav 1.1）"]
 H --> E
```

此图是跨报告的功能映射，不意味着四篇论文共享一套模型权重或计算图。Cog-WM 1.0 Nav 在线预测地图/航点，Manip 的训练期预测头在部署移除；1.5 将历史经验与当前推测分开，Future-all仅训练；Foresight-JEPA 保留内部查询、移除辅助 teacher。

| 时间 | 研究 / 报告 | 机制 | 已测证据 |
| --- | --- | --- | --- |
| 2026-09 | [PAVE](paper-ebkernel-pave.md) · Manip1.0 | 轨迹多时域预测、折外价值质量条件 | v3 LIBERO-Plus87.0%；S1桌面整理/倾倒85.7/92.0% |
| 2026-09 | [GLaM](paper-ebkernel-glam.md) · Nav1.0 | 全局记忆+隐地图/航点双预测 | 同50% HM3D子集 SR86.89/SPL48.35；S1定性 |
| 2026-12 | [LHMM](paper-ebkernel-cog-wm-lhmm.md) · 1.5/Bi-Agent | 固定XR1+LLM工具、显式信息边界 | 历史增强仿真70.6%；榜单独立配置65.2%；Future-all收益混合 |
| 2026-12 | Nav1.1 报告 | Graph-Voxel+Text-Topo，开放词汇/描述实例搜索 | OVON/TextNav 50.36/48.31% SR，SPL18.24/17.01 |
| 2026-12 | [Foresight-JEPA](paper-ebkernel-foresight-jepa.md) | Goal-free stage prompt+16前瞻 queries、V-JEPA 2-AC训练监督 | 24任务仿真 TSR39.29%；未见自动stage或真机 |

### Nav1.1：Graph-Voxel 与 Text-Topo

Graph-Voxel 通过空间位置索引视觉特征，SemanticEvidenceGraph 记录物体、地点、实际视点/朝向与真实走过的连接；SemanticGraphBridge 把检索结果、候选对象与当前地图/核实结果连接。SemanticSearchPolicy 比较返回视点与新探索点的语义相关性、信息价值、可达性及路程成本。当身份及到达均由观察核对才停止。当前报告未公开可运行实现/配置。

| HM3D v0.2 | Cog-WM Nav 1.1 SR / SPL | BSC-Nav SR / SPL |
| --- | ---: | ---: |
| OVON Unseen | 50.36 / 18.24% | 40.20 / 32.50% |
| TextNav | 48.31 / 17.01% | 44.90 / 32.50% |

作者明确采用无预建图 vs 预建图对照；SR +10.16/+3.41pp（相对25.27/7.59%），SPL −14.26/−15.49pp，不能证明同条件效率更高、Text-Topo 单因素贡献或真机性能。其微波炉51步更少是单个成功案例，不是总体均值。

### 白皮书：理论纲领不是实现证明

白皮书由类脑智能产业创新发展联盟组织，具脑磐石为多参编单位之一。其五路分类（显式空间、视频、学习型仿真、JEPA、主动推理）是编委会观察；五层架构从感知抽象、物理/因果表征、时空记忆、反事实推演到行动闭环，配合低数据、泛化、持续学习、能效指标。变分自由能公式是生成模型下的近似后验 KL − 期望 log likelihood，surprisal 是 −log p(o)；非简单像素误差或参数个数。主动推理借助期望自由能权衡偏好与信息价值，不能把普通 latent-MSE、地图写入或任意探索策略都叫主动推理。

## 工程实践

- 证据分层：PAVE 有双任务真实训练/测试；GLaM S1只有定性样例；LHMM 的“Real”65.2 是可部署接口的仿真榜单而非真机；Nav1.1与Foresight-JEPA报告仿真。低功耗、1/10数据目标、通用本体、持续模型更新不能据此确认。
- 1.0官方报告对 Manip 的较早表述98.2/84.6/43.2%，论文修订v3为98.9/87.0/45.2%（不同统计设置），分别引用。
- 1.5报告叙事中事件预测、跨层KV融合、任务后沉淀经验未由论文实测 Future-all 和归档冻结经验单独验证。评估以明确模型、checkpoint、观测与更新版本为准。
- 官网导航/操作总体接口图不是控制器时序。需要 independently 测总重规划延迟、底层控制频率、传感器更新和迟滞，真机部署先验证控制安全。

## 源码运行时序图

**不适用**：官网开放论文/报告及示例介绍，未找到本系列可获取的模型/机器人训练部署源码或权重；RoboCasa 提交标注不开源。公开网站 renderer 和 Markdown 不是机器人控制代码。

## 局限与风险

报告类脑神经映射为功能启发而非生物同构；Nav1.1对照地图条件不同，未见独立逐 episode 记录；论文给出的数字大多为作者报告，榜单为提交方记录而非本次独立复现。原始视频、轨迹、训练和部署源码缺失，产品服务/能效目标不能作为验收指标。

## 关联页面

- [PAVE](paper-ebkernel-pave.md)
- [GLaM](paper-ebkernel-glam.md)
- [Cog-WM LHMM](paper-ebkernel-cog-wm-lhmm.md)
- [Foresight-JEPA](paper-ebkernel-foresight-jepa.md)
- [具身Agent操作策略](../methods/agentic-manipulation-policies.md)
- [开放词汇目标导航](../tasks/zero-shot-object-navigation.md)
- [具身语义认知地图](../concepts/embodied-semantic-cognitive-map.md)

## 推荐继续阅读

- [官方技术博客](https://www.ebkernel.com/blog/)
- [Cog-WM 1.0 原文](https://www.ebkernel.com/research/cog-wm-1.0/)
- [Cog-WM Nav 1.1 原文](https://www.ebkernel.com/research/cog-wm-nav-1.1/)
- [白皮书](https://www.ebkernel.com/assets/cog-wm-whitepaper.pdf)

## 参考来源

- [Cog-WM 1.0](../../sources/sites/ebkernel-cog-wm-1-0.md)
- [Cog-WM 1.5](../../sources/sites/ebkernel-cog-wm-1-5.md)
- [Nav 1.1](../../sources/sites/ebkernel-cog-wm-nav-1-1.md)
- [白皮书](../../sources/sites/ebkernel-cognitive-world-model-whitepaper.md)
- [RoboCasa365榜单记录](../../sources/sites/ebkernel-cog-wm-lhmm-leaderboard.md)
