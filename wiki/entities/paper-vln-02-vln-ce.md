---

type: entity
tags: [paper, vln, vln-survey, navigation, embodied-ai, meta, georgia-tech, oregon-state]
status: complete
updated: 2027-01-02
arxiv: "2004.02857"
summary: "基于 Habitat 将 VLN 从离散导航图迁移到连续 3D 环境，智能体以底层前进/转向在物理空间移动。"
related:
  - ../overview/vln-10-papers-technology-map.md
  - ../overview/vln-category-01-datasets-platforms.md
  - ../tasks/vision-language-navigation.md
  - ../entities/paper-humanoidvln.md
original:
  - ../../sources/papers/vln_survey_02_vln_ce.md
sources:
  - ../../sources/papers/vln_survey_02_vln_ce.md
  - ../../sources/blogs/wechat_shenlan_vln_10_papers_survey.md
  - ../../sources/papers/vln_10_papers_catalog.md
  - ../../sources/papers/humanoidvln_arxiv_2608_12860.md
authors:
  - "Jacob Krantz"
  - "Erik Wijmans"
  - "Arjun Majumdar"
  - "Dhruv Batra"
  - "Stefan Lee"
---

# VLN-CE

**VLN-CE** 收录于 [深蓝具身智能 · VLN 10 项代表性研究](https://mp.weixin.qq.com/s/2_dYaN6IeWn_vvS_jmGqRQ) **第 02/10** 篇，归类为 **01 数据集与仿真平台**。

> 署名核对（2027-01-02）：[arXiv:2004.02857v2 作者元数据](https://arxiv.org/abs/2004.02857v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

基于 Habitat 将 VLN 从离散导航图迁移到连续 3D 环境，智能体以底层前进/转向在物理空间移动。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLN | Vision-and-Language Navigation | 依据自然语言指令在环境中导航的具身任务 |
| R2R | Room-to-Room | Matterport3D 上经典逐步导航指令数据集 |
| VLM | Vision-Language Model | 视觉-语言多模态大模型，NaVid 等路线的骨干 |

## 为什么重要

- 弥合离散图跳转与真实机器人连续运动之间的差距，提供 R2R 对应的连续环境标准 benchmark。
- 基于 Habitat 将 VLN 从离散导航图迁移到连续 3D 环境，智能体以底层前进/转向在物理空间移动。

## 流程总览

```mermaid
flowchart TD
  subgraph DS["数据集构建（§3）"]
    R["R2R nav-graph 轨迹<br/>（MP3D 全景节点序列）"] --> M["节点向下射线投影到 MP3D 网格<br/>取最近可导航点；位移超 0.5m 判无效"]
    M --> A["A* 启发式最短路径逐段验证<br/>相邻 waypoint 0.5m 内可达才保留"]
    A --> V["VLN-CE：4475 条轨迹<br/>+ 预计算底层动作最短路径"]
  end
  subgraph AG["Cross-Modal Attention 模型（§4.2）"]
    I["指令：GloVe → Bi-LSTM → S"] --> ATT
    RGB["RGB → ResNet50 (ImageNet)"] --> H1
    DP["Depth → ResNet50 (PointNav)"] --> H1
    H1["GRU (attn)：池化视觉/深度特征 + 上一动作"] --> ATT["scaled dot-product attention<br/>先注意指令得 ŝ，再以 ŝ 注意 RGB/深度"]
    ATT --> H2["GRU (a)：ŝ, v̂, d̂, 上一动作, h(attn)"]
    H2 --> ACT["动作：前进 0.25m / 左转 15° / 右转 15° / 停止"]
  end
  V -. "训练与评测数据" .-> AG
  TR["训练（§4.3）：teacher forcing + inflection weighting、DAgger、<br/>约 150k 合成轨迹、progress monitor 辅助损失"] -.-> AG
```

图依据：论文 §3（Fig. 2）、§4.1–4.3（Fig. 4b）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 02/10 |
| 分组 | 01 数据集与仿真平台 |
| 出处 | ECCV 2020 · arXiv:2004.02857 |
| 机构 | 俄勒冈州立大学、佐治亚理工学院、Facebook AI Research |

## 核心机制（归纳）

### 1）策展导读要点

**任务形式：** 基于 Habitat 将 VLN 从离散导航图迁移到连续 3D 环境，智能体以底层前进/转向在物理空间移动。

### 2）策展导读要点

**机构/出处：** 俄勒冈州立大学、佐治亚理工学院、Facebook AI Research · ECCV 2020

### 3）策展导读要点

**在 VLN 地图中的位置：** 01 数据集与仿真平台（#02/10）。

## 工程实践

- **部署与复用边界：** 该节点当前无可独立执行的官方源码入口；工程对照应结合原文公开协议、评测条件与关联组件核验。

### 源码运行时序图

**不适用**：已核对 arXiv:2004.02857 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 结论

**VLN-CE 改的是任务定义而不是模型：把 R2R 从离散导航图搬到 Habitat 的连续 3D 环境后，智能体必须用底层前进/转向移动，导航难度的来源随之改变。**

- 它的贡献是给出与 R2R 对应的 **连续环境标准 benchmark**，弥合离散图跳转与真实机器人连续运动之间的差距。
- 正因为设定变了，连续环境与离散图的分数 **不可直接混比**；benchmark 提升也不等于真机部署可行。
- 使用边界：本页为清单索引（ECCV 2020，VLN 地图 [01 数据集与仿真平台](../overview/vln-category-01-datasets-platforms.md) #02/10），量化指标与消融以原文为准。

## 常见误区与局限
1. VLN benchmark 提升不等于真机部署；连续环境 (VLN-CE) 与离散图设定不可直接混比。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作的对比

- **对比离散导航图 R2R 设定**：VLN-CE 将 R2R 从离散导航图节点跳转迁移到 Habitat 连续 3D 环境（底层前进/转向控制），弥合了离散图与真实机器人连续运动间的差距；两者因动作与环境协议不同，评测分数不可直接混比。

## 关联页面

- 技术地图：[vln-10-papers-technology-map.md](../overview/vln-10-papers-technology-map.md)
- 分类 hub：[vln-category-01-datasets-platforms.md](../overview/vln-category-01-datasets-platforms.md)
- 任务页：[vision-language-navigation.md](../tasks/vision-language-navigation.md)
- 后续物理层：[HumanoidVLN](./paper-humanoidvln.md) — 连续动作之后再把双足接触与摔倒算进协议
- 原始 source：[vln_survey_02_vln_ce.md](../../sources/papers/vln_survey_02_vln_ce.md)

## 参考来源

- [vln_survey_02_vln_ce.md](../../sources/papers/vln_survey_02_vln_ce.md) — VLN 10 篇策展摘录
- [vln_10_papers_catalog.md](../../sources/papers/vln_10_papers_catalog.md)
- [wechat_shenlan_vln_10_papers_survey.md](../../sources/blogs/wechat_shenlan_vln_10_papers_survey.md)
- 论文：<https://arxiv.org/abs/2004.02857>
- [arXiv PDF](https://arxiv.org/pdf/2004.02857)：已通读方法部分（实验与附录以略读为准）：§3 VLN-CE 任务与数据集构建、§4 模型与训练方式（§5 实验、§6 讨论略读未细读）

## 推荐继续阅读

- [VLN 10 篇技术地图](../overview/vln-10-papers-technology-map.md)
- [视觉–语言导航（VLN）](../tasks/vision-language-navigation.md)
