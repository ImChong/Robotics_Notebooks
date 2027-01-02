---
type: entity
tags: [paper, manipulation, tro-manip-survey, dexterous-manipulation, reinforcement-learning, zju, nus]
status: complete
updated: 2027-01-02
arxiv: "2602.21811"
summary: "DexRep 手物几何与空间交互表征 + DRL；40 物体训练在 5000+ 未见物体抓取达 87.9% 成功率。"
related:
  - ../overview/tro-manip-5-papers-technology-map.md
  - ../overview/tro-manip-category-02-representation.md
  - ../concepts/contact-rich-manipulation.md
  - ../queries/dexterous-manipulation-data-pipeline.md
original:
  - ../../sources/papers/tro_manip_survey_03_dexrepnet_plus_plus.md
sources:
  - ../../sources/papers/tro_manip_survey_03_dexrepnet_plus_plus.md
  - ../../sources/blogs/wechat_shenlan_tro_manip_5_papers_survey.md
  - ../../sources/papers/tro_manip_5_papers_catalog.md
authors:
  - "Qingtao Liu"
  - "Zhengnan Sun"
  - "Yu Cui"
  - "Haoming Li"
  - "Gaofeng Li"
  - "Lin Shao"
  - "Jiming Chen"
  - "Qi Ye"
---

# DexRepNet++

**DexRepNet++** 收录于 [深蓝具身智能 · T-RO 2026 操作学习精选](https://mp.weixin.qq.com/s/nswA-jCGC3kr9iQjhRRuXQ) **第 03/5** 篇，归类为 **02 三维与手物表征**。

> 署名核对（2027-01-02）：[arXiv:2602.21811v1 作者元数据](https://arxiv.org/abs/2602.21811v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

提出 **DexRep** 手-物几何与空间交互表征，嵌入 DRL 框架学习灵巧操作策略，在极少训练物体上实现对数千未见物体的抓取泛化。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DRL | Deep Reinforcement Learning | 深度强化学习 |
| HOI | Hand-Object Interaction | 手-物交互 |
| Sim2Real | Simulation to Reality | 仿真到真机迁移 |

## 为什么重要

- 多指灵巧手 **高维动作空间 + 复杂接触** 使表征设计成为泛化瓶颈，而非仅 sample efficiency。
- DexRep 强调 **指节与物体表面的相对空间关系** 与表面几何，而非仅物体全局形状。
- 在抓取、手内重定向、双手交接三类任务上相对既有手物表征 **显著提升**。

## 流程总览

```mermaid
flowchart LR
    OBS["当前观测<br/>物体点云 + 手关键点"] --> FO["Occupancy Feature fo<br/>手掌坐标系 10×10×10 体素占据"]
    OBS --> FS["Surface Feature fs<br/>关键点到最近物体表面的距离与法向"]
    FS --> FL["Local-Geo Feature fl<br/>预训练 PointNet 编码器取最近点描述子"]
    FO --> ENC["各分量独立 FC + LayerNorm<br/>(fl 先 BatchNorm)"]
    FS --> ENC
    FL --> ENC
    PROP["本体状态 fprop<br/>关节角 / 速度"] --> ENC
    ENC --> MLP["拼接后进 MLP"]
    MLP --> ACT["动作 a：目标关节位置"]
    ACT --> PD["低层 PD 控制器"]
    PD --> ENV["环境转移，进入下一步观测"]
    ENV --> OBS
    DEMO["GRAB 人类示教<br/>重定向到 Adroit 手"] --> BC["抓取：BC 预训练"]
    BC --> RL["DAPG 式 RL 微调"]
    SCR["手内重定向 / 双手交接<br/>随机初始化策略"] --> RL2["从零 RL 训练"]
```

图依据：论文 §III-B、§IV、§V（Fig. 2、Fig. 3、Fig. 4）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 03/5 |
| 分组 | 02 三维与手物表征 |
| 机构 | 浙江大学（ZJU）；新加坡国立大学（NUS）等 |
| 出处 | IEEE T-RO 2026, vol. 42, pp. 799–818 · arXiv:2602.21811 |
| 论文/项目 | <https://arxiv.org/abs/2602.21811> · <https://lqts.github.io/DexRepNet2/> |

## 核心机制（归纳）

### 1）DexRep 表征

- 捕捉物体表面特征及手-物 **空间关系**。
- 分量包括 **Occupancy Feature**、**Surface Feature**（距离/法向等）、**Local-Geo Feature**（PointNet 等局部几何）。

### 2）三类灵巧任务

| 任务 | 策展亮点 |
|------|----------|
| 抓取 | 40 训练物体 → 5000+ 未见多类物体 **87.9%** 成功率 |
| 手内重定向 | 相对既有表征 **+20%–40%** |
| 双手交接 | 同上；真机多/单摄像头 **sim-to-real gap 较小** |

## 工程实践

- **部署与复用边界：** 该节点当前无可独立执行的官方源码入口；工程对照应结合原文公开协议、评测条件与关联组件核验。

### 源码运行时序图

**不适用**：已核对 arXiv:2602.21811 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 结论

**DexRepNet++ 押的是表征而不是算法：把「指节与物体表面的相对空间关系」显式编码进 DexRep 之后，灵巧操作的泛化瓶颈就从 sample efficiency 转移到了输入表征设计。**

- 真正起作用的是 DexRep 的三个分量（**Occupancy / Surface / Local-Geo**）刻画的是手-物空间关系与表面几何，而非物体全局形状——这解释了为何 40 个训练物体能外推到 5000+ 未见物体、抓取成功率仍达 87.9%。
- 收益不是单任务偶然：手内重定向相对既有手物表征 **+20%–40%**，双手交接同量级，且真机多/单摄像头下 sim-to-real gap 较小，说明表征本身而非某个训练 trick 在承担泛化。
- 适用边界必须划清：它解决的是 **输入表征泛化，不自动解决低层力控与触觉闭环**；需要接触力调节时应与 [Contact-Rich Manipulation](../concepts/contact-rich-manipulation.md) 对照阅读。
- 指标口径：87.9% 等数字来自 **仿真 benchmark**，真机协议与完整指标以原文 PDF / 项目页为准。

## 常见误区与局限
1. DexRep 解决 **输入表征泛化**，不自动解决 **低层力控 / 触觉闭环**——须与接触控制页面对照。
2. 87.9% 等指标来自 **仿真 benchmark**；真机协议以原文为准。

## 实验与评测

- 仿真三类任务 + 真机部署（多/单摄像头）；完整指标见 PDF / 项目页。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。
- [机器人操作](../tasks/manipulation.md) — 延伸阅读，对照机器人操作任务。

## 与其他页面的关系

- 技术地图：[tro-manip-5-papers-technology-map.md](../overview/tro-manip-5-papers-technology-map.md)
- [Canonical Policy（同组姊妹篇）](./paper-tro-manip-02-canonical-policy.md)
- [Contact-Rich Manipulation](../concepts/contact-rich-manipulation.md)

## 参考来源

- [tro_manip_survey_03_dexrepnet_plus_plus.md](../../sources/papers/tro_manip_survey_03_dexrepnet_plus_plus.md)
- [wechat_shenlan_tro_manip_5_papers_survey.md](../../sources/blogs/wechat_shenlan_tro_manip_5_papers_survey.md)
- 论文：<https://arxiv.org/abs/2602.21811>
- [arXiv PDF](https://arxiv.org/pdf/2602.21811)：已通读方法部分（实验与附录以略读为准）：§III 方法概览、§IV DexRep、§V 策略学习

## 推荐继续阅读

- [灵巧操作数据管线与 RL 基建](../queries/dexterous-manipulation-data-pipeline.md)
- [T-Rex（触觉反应式灵巧 VLA）](./paper-trex-tactile-reactive-dexterous-manipulation.md)
