---

type: entity
tags: [paper, vln, vln-survey, navigation, embodied-ai, adelaide, georgia-tech]
status: complete
updated: 2027-01-02
arxiv: "1904.10151"
summary: "高层指令（目标物体 + 大致位置）下的远程导航与目标定位；结合路径标注与物体边界框。"
related:
  - ../overview/vln-10-papers-technology-map.md
  - ../overview/vln-category-01-datasets-platforms.md
  - ../tasks/vision-language-navigation.md
  - ../entities/paper-realm-last-3-meter-vln-grounding.md
sources:
  - ../../sources/papers/vln_survey_03_reverie.md
  - ../../sources/blogs/wechat_shenlan_vln_10_papers_survey.md
  - ../../sources/papers/vln_10_papers_catalog.md
  - ../../sources/papers/realm_last_3_meter_vln_arxiv_2607_03792.md
original: ../../sources/papers/vln_survey_03_reverie.md
authors:
  - "Yuankai Qi"
  - "Qi Wu"
  - "Peter Anderson"
  - "Xin Wang"
  - "William Yang Wang"
  - "Chunhua Shen"
  - "Anton van den Hengel"
---

# REVERIE

**REVERIE** 收录于 [深蓝具身智能 · VLN 10 项代表性研究](https://mp.weixin.qq.com/s/2_dYaN6IeWn_vvS_jmGqRQ) **第 03/10** 篇，归类为 **01 数据集与仿真平台**。

> 署名核对（2027-01-02）：[arXiv:1904.10151v2 作者元数据](https://arxiv.org/abs/1904.10151v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

高层指令（目标物体 + 大致位置）下的远程导航与目标定位；结合路径标注与物体边界框。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLN | Vision-and-Language Navigation | 依据自然语言指令在环境中导航的具身任务 |
| R2R | Room-to-Room | Matterport3D 上经典逐步导航指令数据集 |
| VLM | Vision-Language Model | 视觉-语言多模态大模型，NaVid 等路线的骨干 |

## 为什么重要

- 把 VLN 从「逐步指路」推进到「找到并指认目标」，与视觉 referring 任务深度耦合。
- 高层指令（目标物体 + 大致位置）下的远程导航与目标定位；结合路径标注与物体边界框。

## 流程总览

```mermaid
flowchart TD
  X["高层指令 X + 当前位置全景视图<br/>与可导航视点"] --> PT["Pointer (MAttNet)：指令拆为 subject/location/relationship<br/>对候选视图内物体打分并加权求和"]
  PT --> TOP["每个候选视图取 top-3 匹配物体"]
  TOP --> IM["Interaction Module：类别标签 bi-LSTM + 物体区域 ResNet FC7 均值<br/>与视点特征拼接得到更新后的视点特征"]
  IM --> NV["Navigator (FAST-short)：文本/视觉 co-grounding 注意力 + LSTM<br/>得到 logit，维护候选队列与终止队列"]
  NV --> ACT["选择下一视点 / 停止"]
  ACT -->|"移动到新视点"| X
  ACT --> OUT["输出目标物体边界框（每个 episode 仅一次）"]
  LOSS["训练：L = L_nav（动作交叉熵 + progress monitor MSE）+ λ4 · L_exp（排序损失）"] -.-> NV
```

图依据：论文 §3.1 REVERIE 任务、§4 Interactive Navigator-Pointer Model（Fig. 5、§4.1–4.4）；“输出边界框”一步的衔接为按任务定义的简化画法。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 03/10 |
| 分组 | 01 数据集与仿真平台 |
| 出处 | CVPR 2020 · arXiv:1904.10151 |
| 机构 | Yuankai Qi, Qi Wu, Peter Anderson, Xin Wang 等 |

## 核心原理（归纳）

### 1）策展导读要点

**任务形式：** 高层指令（目标物体 + 大致位置）下的远程导航与目标定位；结合路径标注与物体边界框。

### 2）策展导读要点

**机构/出处：** Yuankai Qi, Qi Wu, Peter Anderson, Xin Wang 等 · CVPR 2020

### 3）策展导读要点

**在 VLN 地图中的位置：** 01 数据集与仿真平台（#03/10）。

## 结论

**REVERIE 把 VLN 的成功判据从「按步走对路」改成「找到并指认目标」，代价是此后的评测必须区分「到达区域」与「看清实例」。**

- 任务形式的关键是高层指令（目标物体 + 大致位置）配上 **路径标注 + 物体边界框**，把远程导航与视觉 referring 深度耦合。
- 本页定位是 **01 数据集与仿真平台**（#03/10），影响力体现在后续方法与指标围绕它演化，而非某个模型分数。
- 最需警惕的评测陷阱：[REALM](../entities/paper-realm-last-3-meter-vln-grounding.md) 表明 REVERIE-CE 的 3 m SR 高不等于看清目标实例，多数高 SR 轨迹在 ONS@0.1m / OracleGS 下仍失败，REVERIE-AIM 为此补上实例中心终点与末段训练样本。
- 离散图设定与连续环境（VLN-CE）不可直接混比，benchmark 提升也不等于真机部署。

## 工程实践

- Interactive Navigator-Pointer 模型联合训练导航交叉熵（+ progress monitor）与物体指代排序损失，每个 episode 在终止时输出目标边界框。

### 源码运行时序图

**不适用**：已核对 arXiv:1904.10151 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 局限与风险：常见误区

1. VLN benchmark 提升不等于真机部署；连续环境 (VLN-CE) 与离散图设定不可直接混比。
2. **REVERIE-CE 的 3 m SR 不等于看清目标实例：** [REALM](../entities/paper-realm-last-3-meter-vln-grounding.md) 表明多数高 SR 轨迹在 **ONS@0.1m / OracleGS** 下仍失败；评测应区分 **区域 waypoint 到达** 与 **实例可见接地**（REVERIE-AIM 数据集为此提供实例中心终点与末段训练样本）。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作的对比

| 对比维度 | REVERIE（本文，#03/10） | [R2R #01](./paper-vln-01-r2r.md) | [VLN-CE #02](./paper-vln-02-vln-ce.md) | [REALM](./paper-realm-last-3-meter-vln-grounding.md) / REVERIE-AIM |
|---|---|---|---|---|
| **指令与任务目标** | **高层目标物体描述 + 远程导航 + 终止边界框指代** | 逐步路径指令 + 离散导航图到达 | 连续动作空间跟随导航指令 | 面向末端 3 m 物体可见接地与实例中心终点校验 |
| **模型与损失特点** | Interactive Navigator-Pointer 联合导航交叉熵与物体指代排序损失 | 经典 Seq2Seq + teacher/student-forcing | 连续底盘步进控制 | 补齐末段可见性与实例接地训练样本 |
| **评测边界提醒** | 原生离散设定与连续变体 REVERIE-CE 均需区分「区域到达」与「看清实例」 | 仅评测路径到达指标 | 连续环境指标不可与离散图混比 | 在 ONS@0.1m / OracleGS 下暴露高 3 m SR 轨迹的末段失败 |

## 关联页面

- 技术地图：[vln-10-papers-technology-map.md](../overview/vln-10-papers-technology-map.md)
- 分类 hub：[vln-category-01-datasets-platforms.md](../overview/vln-category-01-datasets-platforms.md)
- 任务页：[vision-language-navigation.md](../tasks/vision-language-navigation.md)
- **末段接地延伸：** [REALM · Last-3-Meter VLN 实例接地](../entities/paper-realm-last-3-meter-vln-grounding.md) — REVERIE-AIM 与 ONS/GS/OracleGS 指标（CoRL 2026，arXiv:2607.03792；基准与评测套件 `sxyxs/REVERIE-AIM` MIT 已开源）
- 原始 source：[vln_survey_03_reverie.md](../../sources/papers/vln_survey_03_reverie.md)

## 参考来源

- [vln_survey_03_reverie.md](../../sources/papers/vln_survey_03_reverie.md) — VLN 10 篇策展摘录
- [vln_10_papers_catalog.md](../../sources/papers/vln_10_papers_catalog.md)
- [wechat_shenlan_vln_10_papers_survey.md](../../sources/blogs/wechat_shenlan_vln_10_papers_survey.md)
- 论文：<https://arxiv.org/abs/1904.10151>
- [arXiv PDF](https://arxiv.org/pdf/1904.10151)：已通读方法部分（实验与附录以略读为准）：§3.1 任务定义、§3.4 数据采集、§4 Interactive Navigator-Pointer Model、§5.1 实现细节（§5.2 实验结果略读）

## 推荐继续阅读

- [VLN 10 篇技术地图](../overview/vln-10-papers-technology-map.md)
- [视觉–语言导航（VLN）](../tasks/vision-language-navigation.md)
