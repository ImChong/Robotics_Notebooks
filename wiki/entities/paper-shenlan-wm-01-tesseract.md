---

type: entity
tags: [paper, world-models, shenlan-survey, open-source, hkust]
status: complete
updated: 2027-01-02
arxiv: "2504.20995"
venue: ICCV 2025
summary: "首个开源通用 4D 机器人 WM：RGB+深度+法线视频与动作预测，跨域泛化优于 2D 视频 WM。"
related:
  - ../overview/world-models-15-open-source-technology-map.md
  - ../overview/world-models-route-01-cascade.md
  - ../overview/robot-world-models-training-loop-taxonomy.md
  - ../methods/generative-world-models.md
  - ../concepts/world-action-models.md
original:
  - ../../sources/papers/shenlan_wm_survey_01_tesseract.md
sources:
  - ../../sources/papers/shenlan_wm_survey_01_tesseract.md
  - ../../sources/papers/shenlan_world_models_15_reference_catalog.md
  - ../../sources/blogs/wechat_shenlan_world_models_15_open_source_2026.md
authors:
  - "Haoyu Zhen"
  - "Qiao Sun"
  - "Hongxin Zhang"
  - "Junyan Li"
  - "Siyuan Zhou"
  - "Yilun Du"
  - "Chuang Gan"
---

# TesserAct

**TesserAct: Learning 4D Embodied World Models** 收录于 [深蓝具身智能 · 世界模型 15 开源项目专题](https://mp.weixin.qq.com/s/KZT8sI4n7GvHWyM20wN3gg) **第 01/15** 篇，归类为 **01 级联架构**。

> 署名核对（2027-01-02）：[arXiv:2504.20995v1 作者元数据](https://arxiv.org/abs/2504.20995v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

首个开源通用 4D 机器人 WM：RGB+深度+法线视频与动作预测，跨域泛化优于 2D 视频 WM。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 学习环境动态以供想象/规划的世界模型 |
| RGB | Red-Green-Blue | 彩色图像通道，常与深度 (RGB-D) 配合 |

## 为什么重要

- 首个开源通用 4D 机器人 WM：RGB+深度+法线视频与动作预测，跨域泛化优于 2D 视频 WM。
- 属于 [世界模型 15 项目地图](../overview/world-models-15-open-source-technology-map.md) **路线 01**。

## 流程总览

```mermaid
flowchart TD
  A["现有机器人视频数据集<br/>RLBench 仿真 / Fractal / Bridge / SSv2"] --> B["自动标注深度与法线<br/>DSINE / RollingDepth / Marigold"]
  B --> C["RGB-DN 4D 具身视频数据集"]
  C --> D["CogVideoX 3D VAE 分别编码<br/>RGB / Depth / Normal"]
  D --> E["加噪潜变量 + 首帧潜变量<br/>三个 Projector 嵌入后求和"]
  T["文本指令 + 机械臂名称"] --> F
  E --> F["DiT 主干<br/>CogVideoX 初始化微调"]
  F --> G["RGB 输出 Projector<br/>预测 RGB 噪声"]
  F --> H["DN 输出 Projector<br/>结合 Conv3D 融合特征"]
  G --> H
  G --> I["生成 RGB-DN 视频"]
  H --> I
  I --> J["4D 场景重建<br/>法线积分 + 光流一致性 + 正则损失逐帧优化深度"]
  J --> K["4D 点云序列"]
  K --> L["逆动力学模型<br/>PointNet + 指令嵌入 + MLP"]
  L --> M["7-DoF 动作"]
```

图依据：论文 §4.1–§4.4 / Fig.2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 01/15 |
| 路线 | 01 级联架构 |
| 出处 | ICCV 2025 |
| 文内引用 | 75（2026-06-02，策展） |
| arXiv | [2504.20995](https://arxiv.org/abs/2504.20995) |

## 核心机制（归纳）

### 1）策展导读要点

先预测未来视觉/潜特征（视频、RGB-D、法线等），再由独立或轻量动作头解码控制指令；误差在级联各段传递，工程上易拆模块复用。

### 2）策展导读要点

首个开源通用 4D 机器人 WM：RGB+深度+法线视频与动作预测，跨域泛化优于 2D 视频 WM。

## 工程实践

- **部署与复用边界：** 该节点当前无可独立执行的官方源码入口；工程对照应结合原文公开协议、评测条件与关联组件核验。

### 源码运行时序图

**不适用**：已核对 arXiv:2504.20995 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 结论

**TesserAct 的定位是「级联世界模型的 4D 开源起点」：把预测目标从 2D 视频扩到 RGB + 深度 + 法线，再交由动作预测解出控制，用几何维度换跨域泛化。**

- 真正起作用的是 **4D 预测目标本身**——多出的深度与法线通道给了它相对 2D 视频 WM 的跨域泛化余量，而不是更大的生成骨干。
- 级联架构的取舍是对称的：模块易拆易复用（工程友好），代价是 **误差沿各段传递**；这是路线 01 的共性，不是本工作独有的缺陷。
- 本页为清单索引：出处（ICCV 2025）与文内引用可查，但 **量化 benchmark、消融与实机指标须回原文 PDF / 项目页**；复现前核对 License 与权重，引用量与下游控制增益之间没有简单线性关系。

## 常见误区与局限
1. 开源 WM 项目的引用量与 **控制一致性/下游任务增益** 无简单线性关系；复现前需核对 License 与权重。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作的对比

- **对比 2D 视频世界模型**：TesserAct 将预测空间从 2D RGB 视频扩展至 4D（RGB + 深度 + 法线）几何与动态预测，在跨场景、跨机器人形态泛化上优于纯 2D 视频世界模型；详细量化对比以原文 PDF 与同栈总览页为准。

## 关联页面

- 路线 hub：[world-models-route-01-cascade.md](../overview/world-models-route-01-cascade.md)
- 总地图：[world-models-15-open-source-technology-map.md](../overview/world-models-15-open-source-technology-map.md)
- 原始 source：[shenlan_wm_survey_01_tesseract.md](../../sources/papers/shenlan_wm_survey_01_tesseract.md)
- [Generative World Models (生成式世界模型)](../methods/generative-world-models.md)：TesserAct 属于生成式世界模型路线，通过联合预测 RGB、深度与法线视频并经逆动力学解码 7-DoF 动作。
- [Manipulation](../tasks/manipulation.md)：该工作在 RLBench、Fractal 与 Bridge 等操作数据上预测 4D 场景演化并生成机械臂操作动作。

## 参考来源

- [shenlan_wm_survey_01_tesseract.md](../../sources/papers/shenlan_wm_survey_01_tesseract.md)
- [shenlan_world_models_15_reference_catalog.md](../../sources/papers/shenlan_world_models_15_reference_catalog.md)
- [wechat_shenlan_world_models_15_open_source_2026.md](../../sources/blogs/wechat_shenlan_world_models_15_open_source_2026.md)
- [arXiv PDF](https://arxiv.org/pdf/2504.20995)：已通读方法部分（实验与附录以略读为准）：§4.1 数据集、§4.2 模型架构与训练、§4.3 4D 场景重建、§4.4 动作规划，略读 §5.2 实验设定

## 推荐继续阅读

- [arXiv:2504.20995](https://arxiv.org/abs/2504.20995) — 论文全文
- [深蓝具身智能原文](https://mp.weixin.qq.com/s/KZT8sI4n7GvHWyM20wN3gg)
