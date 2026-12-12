---
type: entity
tags:
  - paper
  - vln
  - dataset
  - multilingual
  - navigation
status: complete
updated: 2026-12-12
arxiv: "2010.07954"
related:
  - ./light-origins.md
  - ../overview/lightorigins-3blogs-technology-map.md
  - ./paper-lightnav-0.md
  - ./light-react.md
  - ./paper-light-loco-parkour.md
original: ../../sources/papers/health-next200-124-rxr.md
sources:
  - ../../sources/papers/health-next200-124-rxr.md
  - ../../sources/papers/rxr_emnlp_2020.md
  - ../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md
summary: "RxR：多语言 VLN 数据集与 dense spatiotemporal grounding；LightNav-0 SFT 数据池组分之一。"
---

# RxR

**RxR**（Room-Across-Room: Multilingual VLN with Dense Spatiotemporal Grounding）在 [Light Origins · LightNav-0：以规模化 Real2Sim2Real 实现零样本通用导航](https://www.lightorigins.com/blog/lightnav-0) 中被引用。

## 一句话定义

**多语言 VLN 数据集与 dense spatiotemporal grounding；LightNav-0 SFT 数据池组分之一。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLM | Vision-Language Model | 视觉-语言多模态模型 |
| VLN | Vision-and-Language Navigation | 视觉-语言导航 |
| ER | Embodied Reasoning | 具身推理；LightNav 第一阶段中期训练 |
| RL | Reinforcement Learning | 强化学习 |
| R2S2R | Real-to-Sim-to-Real | 真场景→仿真合成→真机部署 |

## 为什么重要

- LightNav 第二阶段对齐 SFT 的公开导航语料对照。
- 博客 ingest 独立节点（非重复 stub）；见 [3 篇技术地图](../overview/lightorigins-3blogs-technology-map.md)。

## 流程总览

```mermaid
flowchart TD
  A["Matterport3D：90 个室内环境的全景图与导航图 P<br/>+ 人工房间标注"] --> B["两级路径采样（§3）"]
  B --> B1["房间图 R：房间为顶点，相连房间之间有边"]
  B1 --> B2["枚举至多 5 个房间、两个楼层的房间路径<br/>起点 / 终点在首尾房间内均匀采样，取全景图最短路径"]
  B2 --> B3["贪心选择以提高全景图覆盖<br/>偏好非最短路径，最大路径长度 40 m，每环境至多 500 条"]
  B3 --> S["16522 条路径，按 Matterport3D / R2R 环境划分：<br/>train / val-seen / val-unseen / test"]
  S --> G["Guide 任务（§4）：在模拟第一人称环境中边走边口述路径指令<br/>工具记录虚拟相机 6-DOF 位姿"]
  G --> G1["Guide 自己转写音频；ASR 时间戳转写与人工转写用 DTW 对齐<br/>得到逐词与位姿对齐的轨迹"]
  G1 --> F["Follower 任务：另一标注者按指令导航，记录位姿轨迹"]
  F --> V{"Follower 在终点 3 m 内到达？"}
  V -- 是 --> K["保留该 Guide-Follower 对<br/>（重试时，三组中最成功的一对入选）"]
  V -- 否 --> V2["配第二个 Follower；<br/>仍失败则路径重新入队，生成新的 Guide 与 Follower"]
  V2 --> K
  K --> O["RxR：英语 / 印地语 / 泰卢固语，<br/>每语言每路径 3 条指令，附 Guide 与 Follower 位姿轨迹"]
  O --> EV["基线与指标（§4–§5）：PL、NE、SR、SPL、SDTW、nDTW"]
```

图依据：数据采集与标注流程图，依据论文 §3（Two-Level Path Sampling，含 Path Statistics）、§4（Data Collection and Metrics：Guide Task、Follower Task、Dataset Analysis）；§5 基线实验仅对应最后一个指标节点。

## 核心信息

| 项 | 内容 |
|----|------|
| **类型** | paper |
| **出处** | EMNLP 2020 |
| **开源** | **数据集公开** |
| **arXiv** | [2010.07954](https://arxiv.org/abs/2010.07954) |
| **重定向就绪度** | 指令–轨迹语料而非动作数据，**不涉及动作重定向**；作为策略输入需按目标本体的相机视场、步长与动作空间重新离散化，跨本体迁移口径 **待核实** |


## 源码运行时序图

**不适用**（截至入库日无官方可运行实现，或仅有博客/论文叙述）。

## 实验与评测

- **评的是什么：** RxR 是 **数据集/基准**，主指标沿用 VLN 家族的路径保真类指标（SR、SPL、以及对齐路径形状的 nDTW 一族）；其特色在 **多语言**（英/印地/泰卢固）与 **dense spatiotemporal grounding**——指令的每一段与轨迹的每一步对齐。
- **它为什么比早期 VLN 难：** 指令更长、跨语言、且带逐时刻的视觉落点标注，模型不能靠「走到某个显著地标就算对」蒙混过关。
- **在 LightNav 中的位置：** 作为 [LightNav-0](./paper-lightnav-0.md) 第二阶段 **对齐 SFT** 的公开导航语料对照，衡量的是语料覆盖面而非模型能力。
- **数值口径：** 本页为博客 ingest 级摘要，**未复核逐项分数**；各方法成绩 **以 [原文](https://arxiv.org/abs/2010.07954)（EMNLP 2020）与官方 leaderboard 为准**。

## 与其他工作对比

| 维度 | RxR（本页） | 早期单语 VLN 指令集 | [SRDF](./paper-srdf-vln-flywheel.md) 等数据自举工作 |
|------|-------------|---------------------|------------------------------------------------------|
| 数据来源 | **人工采集**，多语言 | 人工采集，单语 | **模型自生成 + 自精炼** |
| 标注粒度 | dense spatiotemporal grounding | 指令级 | 视管线而定 |
| 规模上限 | 受人工成本约束 | 同左 | 可扩展，但受生成质量约束 |
| 主要风险 | 采集成本高 | 地标捷径 | 自举回路里的错误累积 |

- **人工语料与自举语料是互补的两端：** RxR 提供 **高保真但有限** 的对齐信号，SRDF 一类飞轮提供 **可扩展但需过滤** 的量；LightNav 的 SFT 数据池同时用到两者，正是因为单独任何一端都不够。
- **多语言不是附加项：** 跨语言的指代与空间词用法差异，会暴露模型是在 **理解空间关系** 还是在 **记英文模板**——这是 RxR 相对单语基准最难被替代的价值。

## 结论

**RxR 在 Light Origins 三篇 Tech Blog 引用链中承担「LightNav 第二阶段对齐 SFT 的公开导航语料对照。…」角色——部署前以 arXiv/项目页与开源状态为准。**

1. 开源：**数据集公开**；勿凭博客脚注臆断可复现性。
2. 与 [Light REACT](./light-react.md) / [LightNav-0](./paper-lightnav-0.md) / [Light-Loco-Parkour](./paper-light-loco-parkour.md) 按能力轴交叉阅读。
3. 定量指标以原文 PDF 为准；本页为博客 ingest 级摘要。

## 关联页面

- [亮源新创（Light Origins）](./light-origins.md)
- [lightorigins-3blogs-technology-map](../overview/lightorigins-3blogs-technology-map.md)
- [LightNav-0](./paper-lightnav-0.md)
- [Light REACT](./light-react.md)
- [视觉–语言导航（Vision-and-Language Navigation, VLN）](../tasks/vision-language-navigation.md)：RxR 是多语言视觉–语言导航的典型基准数据集，提供带密集时空对齐标注的室内导航轨迹。
- [Robot Navigation Workflow · 机器人导航与路径执行](../methods/robot-navigation-workflow.md)：数据集构建的导航图路径采样与指令对齐观测可支持端到端导航策略的监督微调与评测。

## 参考来源

- [固定版本原文核对](../../sources/papers/health-next200-124-rxr.md)

- [rxr_emnlp_2020.md](../../sources/papers/rxr_emnlp_2020.md)
- [lightorigins_lightnav_0_2026-09-01.md](../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md)
- [Tech Blog](https://www.lightorigins.com/blog/lightnav-0)
- [arXiv PDF](https://arxiv.org/pdf/2010.07954)：已读与流程图相关的章节（其余部分以略读为准）：摘要、§1、§2、§3、§4（含 Tab. 2 与 Tab. 4）；§5 实验设置与结果略读

## 推荐继续阅读

- [Light Origins 官网](https://www.lightorigins.com/)
- [3 篇技术地图](../overview/lightorigins-3blogs-technology-map.md)

## 工程实践

比较导航代理时固定语言、环境划分和轨迹监督，并分开跟踪成功率与路径指标。

## 局限与风险

Matterport 数字环境中的语言导航实验不是物理机器人避障测试。

## 原文核对：评测口径

表 5 在 RxR 未见验证划分中比较单语、多语、翻译扩增及视觉监督；Guide 加 Follower 轨迹为各语种带来收益，交叉翻译额外增广却没有一致改善。

Matterport 数字环境中的语言导航实验不是物理机器人避障测试。
