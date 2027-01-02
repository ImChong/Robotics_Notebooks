---
type: entity
tags: [paper, vln, vln-survey, navigation, embodied-ai, pku]
status: complete
updated: 2027-01-02
arxiv: "2402.15852"
summary: "将导航历史建模为视频流输入 Vicuna-7B VLM，仅依赖 RGB 视频流输出前进/转向等底层动作。"
related:
  - ../overview/vln-10-papers-technology-map.md
  - ../overview/vln-category-02-algorithm-frameworks.md
  - ../tasks/vision-language-navigation.md
sources:
  - ../../sources/papers/vln_survey_10_navid.md
  - ../../sources/blogs/wechat_shenlan_vln_10_papers_survey.md
  - ../../sources/papers/vln_10_papers_catalog.md
original: ../../sources/papers/vln_survey_10_navid.md
authors:
  - "Jiazhao Zhang"
  - "Kunyu Wang"
  - "Rongtao Xu"
  - "Gengze Zhou"
  - "Yicong Hong"
  - "Xiaomeng Fang"
  - "Qi Wu"
  - "Zhizheng Zhang"
  - "He Wang"
---

# NaVid

**NaVid** 收录于 [深蓝具身智能 · VLN 10 项代表性研究](https://mp.weixin.qq.com/s/2_dYaN6IeWn_vvS_jmGqRQ) **第 10/10** 篇，归类为 **02 算法框架**。

> 署名核对（2027-01-02）：[arXiv:2402.15852v7 作者元数据](https://arxiv.org/abs/2402.15852v7)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

将导航历史建模为视频流输入 Vicuna-7B VLM，仅依赖 RGB 视频流输出前进/转向等底层动作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLN | Vision-and-Language Navigation | 依据自然语言指令在环境中导航的具身任务 |
| R2R | Room-to-Room | Matterport3D 上经典逐步导航指令数据集 |
| VLM | Vision-Language Model | 视觉-语言多模态大模型，NaVid 等路线的骨干 |

## 为什么重要

- 代表 VLN 与大模型融合方向：无需显式地图/里程计/深度，仿真与 Turtlebot4 真机均验证可行。
- 将导航历史建模为视频流输入 Vicuna-7B VLM，仅依赖 RGB 视频流输出前进/转向等底层动作。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 10/10 |
| 分组 | 02 算法框架 |
| 出处 | RSS 2024 · arXiv:2402.15852 |
| 机构 | 北京大学、BAAI 等 |

## 流程总览

```mermaid
flowchart TD
  V["单目 RGB 视频 x_0..x_t"] --> EN["EVA-CLIP 视觉编码 X_t (256 patch)"]
  I["自然语言指令 I"] --> QG
  EN --> QG["Q-Former 查询生成器 G_Q<br/>得到指令感知 Query Q_t"]
  QG --> TQ["指令查询 token<br/>cross-attention + 池化 + 投影 P_Q, 每帧 1 个"]
  EN --> GP["Grid pooling + 投影 P_V<br/>指令无关 token"]
  GP --> HC["历史帧 4 个 / 当前帧 64 个"]
  TQ --> SEQ
  HC --> SEQ["拼接序列<br/>HIS 历史 /HIS, OBS 当前帧 /OBS, NAV 指令"]
  I --> SEQ
  SEQ --> LLM["Vicuna-7B LLM"]
  LLM --> TXT["语言形式输出的下一步动作"]
  TXT --> PS["正则解析器"]
  PS --> ACT["FORWARD 距离 / TURN-LEFT 角度 / TURN-RIGHT 角度 / STOP"]
  subgraph TR["混合训练"]
    T1["oracle 轨迹 320k + 非 oracle 轨迹 180k"] --> T3["联合训练"]
    T2["辅助任务: 指令推理 10k + 视频问答"] --> T3
  end
  T3 -.-> LLM
```

图依据：论文 §III–IV / Fig.2–3。

## 核心机制（归纳）

### 1）策展导读要点

**任务形式：** 将导航历史建模为视频流输入 Vicuna-7B VLM，仅依赖 RGB 视频流输出前进/转向等底层动作。

### 2）策展导读要点

**机构/出处：** 北京大学、BAAI 等 · RSS 2024

### 3）策展导读要点

**在 VLN 地图中的位置：** 02 算法框架（#10/10）。

## 结论

**NaVid 把导航历史当成视频喂给 VLM，主张的是「省掉显式地图、里程计与深度」这一取舍，而不是更强的几何建模。**

- 关键机制是以 Vicuna-7B VLM 处理 RGB 视频流形式的历史，直接输出前进/转向等底层动作，代表 VLN 与大模型融合的路线。
- 证据覆盖仿真与 Turtlebot4 真机，说明纯 RGB 输入在该设定下可行；代价是能力与算力负担都转移到了 VLM 侧。
- 使用边界：本页为清单索引（RSS 2024，VLN 地图 [02 算法框架](../overview/vln-category-02-algorithm-frameworks.md) #10/10），量化指标以原文为准；benchmark 提升不等于真机部署。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

### 源码运行时序图

**不适用**：已核对 arXiv:2402.15852 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 常见误区与局限

1. VLN benchmark 提升不等于真机部署；连续环境 (VLN-CE) 与离散图设定不可直接混比。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作的对比

| 对比维度 | NaVid（本文，RSS 2024） | [ETPNav #09](./paper-vln-09-etpnav.md) / [DUET #07](./paper-vln-07-duet.md) | [HAMT #06](./paper-vln-06-hamt.md) | [Uni-NaVid](../overview/vln-open-source-repro-paradigms.md) / [HumanoidVLN](./paper-humanoidvln.md) |
|---|---|---|---|---|
| **感知与地图假设** | **仅单目 RGB 视频流**，省去显式导航图、深度图与里程计 | 依赖显式拓扑建图、全景视角或深度/里程计模块 | 依赖离散导航图与全景视点序列 | Uni-NaVid 为后续开源 VLA 导航复现框架（勿合并节点）；HumanoidVLN 面向人形物理步态执行 |
| **模型与动作接口** | EVA-CLIP + Q-Former（历史 4 token/帧、当前 64 token）→ Vicuna-7B 输出文本动作并正则解析为 `FORWARD`/`TURN`/`STOP` | 拓扑路点规划或离散视点选择 | 跨模态 Transformer + 可导航视图选择 | 各自延续 VLM/VLA 端到端导航或物理真机拓展 |
| **验证范围** | 连续环境仿真与 Turtlebot4 真机验证 | ETPNav 面向连续环境仿真拓扑规划；DUET 面向离散图 | 离散图设定 | 面向多任务泛化或物理人形部署 |

## 关联页面

- 技术地图：[vln-10-papers-technology-map.md](../overview/vln-10-papers-technology-map.md)
- 分类 hub：[vln-category-02-algorithm-frameworks.md](../overview/vln-category-02-algorithm-frameworks.md)
- 任务页：[vision-language-navigation.md](../tasks/vision-language-navigation.md)
- 原始 source：[vln_survey_10_navid.md](../../sources/papers/vln_survey_10_navid.md)

## 参考来源

- [vln_survey_10_navid.md](../../sources/papers/vln_survey_10_navid.md) — VLN 10 篇策展摘录
- [vln_10_papers_catalog.md](../../sources/papers/vln_10_papers_catalog.md)
- [wechat_shenlan_vln_10_papers_survey.md](../../sources/blogs/wechat_shenlan_vln_10_papers_survey.md)
- 论文：<https://arxiv.org/abs/2402.15852>
- arXiv PDF：<https://arxiv.org/pdf/2402.15852>（已通读方法部分（实验与附录以略读为准）：方法 §III–IV、实验）

## 推荐继续阅读

- [VLN 10 篇技术地图](../overview/vln-10-papers-technology-map.md)
- [视觉–语言导航（VLN）](../tasks/vision-language-navigation.md)
