---

type: entity
tags: [paper, world-models, shenlan-survey, open-source, toyota-research]
status: complete
updated: 2027-01-02
arxiv: "2508.00795"
venue: —
summary: "视频生成 + 动作扩散模块化端到端；无动作视频对泛化至关重要。"
related:
  - ../overview/world-models-15-open-source-technology-map.md
  - ../overview/world-models-route-01-cascade.md
  - ../overview/robot-world-models-training-loop-taxonomy.md
  - ../methods/generative-world-models.md
  - ../concepts/world-action-models.md
original:
  - ../../sources/papers/shenlan_wm_survey_06_video-gen-robot-policies.md
sources:
  - ../../sources/papers/shenlan_wm_survey_06_video-gen-robot-policies.md
  - ../../sources/papers/shenlan_world_models_15_reference_catalog.md
  - ../../sources/blogs/wechat_shenlan_world_models_15_open_source_2026.md
authors:
  - "Junbang Liang"
  - "Pavel Tokmakov"
  - "Ruoshi Liu"
  - "Sruthi Sudhakar"
  - "Paarth Shah"
  - "Rares Ambrus"
  - "Carl Vondrick"
---

# Video Generators are Robot Policies

**Video Generators are Robot Policies** 收录于 [深蓝具身智能 · 世界模型 15 开源项目专题](https://mp.weixin.qq.com/s/KZT8sI4n7GvHWyM20wN3gg) **第 06/15** 篇，归类为 **01 级联架构**。

> 署名核对（2027-01-02）：[arXiv:2508.00795v1 作者元数据](https://arxiv.org/abs/2508.00795v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

视频生成 + 动作扩散模块化端到端；无动作视频对泛化至关重要。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 学习环境动态以供想象/规划的世界模型 |
| VLA | Vision-Language-Action | 视觉-语言-动作端到端策略模型 |
| RGB-D | RGB + Depth | 彩色图与深度图联合感知 |

## 为什么重要

- 视频生成 + 动作扩散模块化端到端；无动作视频对泛化至关重要。
- 属于 [世界模型 15 项目地图](../overview/world-models-15-open-source-technology-map.md) **路线 01**。

## 流程总览

```mermaid
flowchart TD
  A["初始场景图像 v0 + 任务描述 c<br/>（CLIP 编码，经 cross-attention 注入）"] --> V
  N1["未来帧噪声"] --> V
  V["Video U-Net μθ（基于 SVD）<br/>v0 经 VAE 通道拼接，逐去噪步生成视频潜变量"]
  V --> P["预测视频帧 {v̂_t}"]
  V --> H["取解码器 5 层隐层特征（第 9/14/17/20/23 层）<br/>CNN adapter 压成全局向量 h_i"]
  N2["动作噪声"] --> AU
  H --> AU["Action U-Net αθ（1D CNN，改自 Diffusion Policy）"]
  AU --> ACT["机器人末端动作序列 {a_t}，直接执行"]
  TR["训练分两阶段：先训练视频预测，再用行为克隆训练动作头<br/>L_action 的梯度不回传 Video U-Net"] -.-> V
```

图依据：论文 §3.1–3.3 / Fig. 2、式 (1)–(5)。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 06/15 |
| 路线 | 01 级联架构 |
| 出处 | — |
| 文内引用 | 41（2026-06-02，策展） |
| arXiv | [2508.00795](https://arxiv.org/abs/2508.00795) |

## 核心机制（归纳）

### 1）策展导读要点

先预测未来视觉/潜特征（视频、RGB-D、法线等），再由独立或轻量动作头解码控制指令；误差在级联各段传递，工程上易拆模块复用。

### 2）策展导读要点

视频生成 + 动作扩散模块化端到端；无动作视频对泛化至关重要。

## 工程实践

- **部署与复用边界：** 该节点当前无可独立执行的官方源码入口；工程对照应结合原文公开协议、评测条件与关联组件核验。

### 源码运行时序图

**不适用**：已核对 arXiv:2508.00795 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 结论

**这项工作把视频生成器直接当机器人策略用：视频生成 + 动作扩散的模块化端到端结构，真正的筹码是「无动作视频也能贡献泛化」。**

- 起作用的关键不是动作头，而是 **无动作视频数据**——它绕开了动作标注瓶颈，被本页明确标为泛化的必要条件而非可选增益。
- 模块化让视频生成段与动作解码段可分别复用与替换，但仍付级联的代价：**误差在各段之间传递**，端到端指标不等于单段指标之和。
- 本页为清单索引（arXiv:2508.00795，路线 01 级联架构）：**具体 benchmark 与消融以原文为准**；开源项目的引用量不能代表控制一致性或下游任务增益。

## 常见误区与局限
1. 开源 WM 项目的引用量与 **控制一致性/下游任务增益** 无简单线性关系；复现前需核对 License 与权重。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他页面的关系

- 路线 hub：[world-models-route-01-cascade.md](../overview/world-models-route-01-cascade.md)
- 总地图：[world-models-15-open-source-technology-map.md](../overview/world-models-15-open-source-technology-map.md)
- 原始 source：[shenlan_wm_survey_06_video-gen-robot-policies.md](../../sources/papers/shenlan_wm_survey_06_video-gen-robot-policies.md)

## 关联页面

- [扩散运动生成](../methods/diffusion-motion-generation.md)：了解动作序列生成。
- [行为克隆](../methods/behavior-cloning.md)：用于理解示范监督训练。

## 参考来源

- [shenlan_wm_survey_06_video-gen-robot-policies.md](../../sources/papers/shenlan_wm_survey_06_video-gen-robot-policies.md)
- [shenlan_world_models_15_reference_catalog.md](../../sources/papers/shenlan_world_models_15_reference_catalog.md)
- [wechat_shenlan_world_models_15_open_source_2026.md](../../sources/blogs/wechat_shenlan_world_models_15_open_source_2026.md)
- [arXiv PDF](https://arxiv.org/pdf/2508.00795)：已通读方法部分（实验与附录以略读为准）：§3 Methods（3.1 概览、3.2 架构、3.3 学习）、Fig. 2

## 推荐继续阅读

- [arXiv:2508.00795](https://arxiv.org/abs/2508.00795) — 论文全文
- [深蓝具身智能原文](https://mp.weixin.qq.com/s/KZT8sI4n7GvHWyM20wN3gg)
